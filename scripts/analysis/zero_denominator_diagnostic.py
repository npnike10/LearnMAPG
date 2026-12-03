"""Unified zero-denominator PBRS diagnostic for any TabularDynamicsAdapter environment.

Supports:
  - Registered repository adapters/oracles (e.g. stage_gate_mmdp, full_enumeration, or any custom adapter/oracle),
  - Built-in micro-LBF (4x4, 2-player) and micro-RWARE (1x4, 2-agent) tabular wrappers
    using the real lbforaging and rware engines.

Constructs M Phi = r directly from LearnabilityPotentialSolver operators, checks
rank(M) vs rank([M | r]), reports least-squares residuals (globally and per-state),
verifies non-degeneracy of shaped rewards, and inspects the uniform-policy GEP.
"""

import argparse
from collections import deque
from itertools import product
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch as th

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils.dynamics_adapters import TabularDynamicsAdapter, build_dynamics_adapter  # noqa: E402
from utils.learnability_pbrs import LearnabilityPotentialSolver  # noqa: E402
from utils.reward_oracles import build_reward_oracle  # noqa: E402

TOL = 1e-9


# ---------------------------------------------------------------------------
# Built-in Micro-LBF and Micro-RWARE TabularDynamicsAdapter wrappers
# ---------------------------------------------------------------------------

class MicroLBFTabularModel:
    """Exact reachable-state tabular wrapper around lbforaging.ForagingEnv."""

    def __init__(self, args):
        from lbforaging.foraging.environment import ForagingEnv

        self.n_agents = 2
        self.n_actions = 6
        field_size = getattr(args, "lbf_field_size", (4, 4))
        max_num_food = getattr(args, "lbf_max_num_food", 1)
        force_coop = getattr(args, "lbf_force_coop", True)
        food_level = getattr(args, "lbf_food_level", 2 if force_coop else 1)
        penalty = getattr(args, "lbf_penalty", 0.0)
        seed = getattr(args, "lbf_seed", 0)
        mask_invalid = getattr(args, "lbf_mask_invalid", True)

        env = ForagingEnv(
            players=2,
            min_player_level=1,
            max_player_level=1,
            min_food_level=food_level,
            max_food_level=food_level,
            field_size=field_size,
            max_num_food=max_num_food,
            sight=max(field_size),
            max_episode_steps=50,
            force_coop=force_coop,
            normalize_reward=True,
            penalty=penalty,
        )
        env.reset(seed=seed)
        if env.field.sum() <= 0:
            raise ValueError("Micro-LBF failed to spawn food for given seed/params.")
        initial_food = env._food_spawned

        def get_state():
            if env.field.sum() == 0:
                return ("TERM",)
            return (
                tuple(env.field.ravel().tolist()),
                tuple((int(p.position[0]), int(p.position[1]), int(p.level)) for p in env.players),
            )

        def set_state(st):
            if st == ("TERM",):
                env.field[:] = 0
                env._game_over = True
                env._food_spawned = initial_food
                return
            field_flat, players = st
            env.field = np.array(field_flat, dtype=int).reshape(env.field.shape)
            for p, (r, c, lvl) in zip(env.players, players):
                p.position = (r, c)
                p.level = lvl
            env._food_spawned = initial_food
            env.current_step = 0
            env._game_over = False
            env._gen_valid_moves()

        init_s = get_state()
        state_to_idx = {init_s: 0}
        idx_to_state = [init_s]
        transitions = {}
        rewards = {}
        valid_actions = {}

        q = deque([init_s])
        while q:
            s = q.popleft()
            s_idx = state_to_idx[s]
            if s == ("TERM",):
                valid_actions[s_idx] = (tuple(range(6)), tuple(range(6)))
                for a0, a1 in product(range(6), repeat=2):
                    transitions[(s_idx, a0, a1)] = s_idx
                    rewards[(s_idx, a0, a1)] = 0.0
                continue
            set_state(s)
            va = (
                tuple(tuple(a.value for a in env._valid_actions[p]) for p in env.players)
                if mask_invalid
                else (tuple(range(6)), tuple(range(6)))
            )
            valid_actions[s_idx] = va
            for a0, a1 in product(range(6), repeat=2):
                set_state(s)
                _, rews, done, _, _ = env.step((a0, a1))
                ns = ("TERM",) if done else get_state()
                if ns not in state_to_idx:
                    state_to_idx[ns] = len(idx_to_state)
                    idx_to_state.append(ns)
                    q.append(ns)
                transitions[(s_idx, a0, a1)] = state_to_idx[ns]
                rewards[(s_idx, a0, a1)] = float(sum(rews))

        self.num_states = len(idx_to_state)
        self.terminal_state = state_to_idx[("TERM",)]
        self.nonterminal_states = [s for s in range(self.num_states) if s != self.terminal_state]
        self.P_full = np.zeros((self.num_states, 6, 6, self.num_states), dtype=np.float64)
        self.R_full = np.zeros((self.num_states, 6, 6), dtype=np.float64)
        self.avail_table = np.zeros((self.num_states, 2, 6), dtype=np.int64)
        for s_idx in range(self.num_states):
            va0, va1 = valid_actions[s_idx]
            self.avail_table[s_idx, 0, list(va0)] = 1
            self.avail_table[s_idx, 1, list(va1)] = 1
            for a0, a1 in product(range(6), repeat=2):
                self.P_full[s_idx, a0, a1, transitions[(s_idx, a0, a1)]] = 1.0
                self.R_full[s_idx, a0, a1] = rewards[(s_idx, a0, a1)]


class MicroRWARETabularModel:
    """Exact reachable-state tabular wrapper around rware.Warehouse (+1 dummy terminal state)."""

    def __init__(self, args):
        from rware.warehouse import RewardType, Warehouse

        self.n_agents = 2
        self.n_actions = 5
        layout = getattr(args, "rware_layout", "x.gx")
        req_size = getattr(args, "rware_req_size", 1)
        reward_type = getattr(args, "rware_reward_type", RewardType.GLOBAL)
        seed = getattr(args, "rware_seed", 0)

        env = Warehouse(
            shelf_columns=1,
            column_height=1,
            shelf_rows=1,
            n_agents=2,
            msg_bits=0,
            sensor_range=1,
            request_queue_size=req_size,
            max_inactivity_steps=None,
            max_steps=500,
            reward_type=reward_type,
            layout=layout,
        )
        env.reset(seed=seed)

        def get_state():
            shelfs = tuple((int(s.x), int(s.y)) for s in env.shelfs)
            reqs = tuple(int(s.id) for s in env.request_queue)
            agents = tuple(
                (
                    int(a.x),
                    int(a.y),
                    int(a.dir.value),
                    int(a.carrying_shelf.id) if a.carrying_shelf else 0,
                    bool(a.has_delivered),
                )
                for a in env.agents
            )
            return (shelfs, reqs, agents)

        def set_state(st):
            shelfs, reqs, agents = st
            for s, (x, y) in zip(env.shelfs, shelfs):
                s.x, s.y = x, y
            env.request_queue = [env.shelfs[sid - 1] for sid in reqs]
            for a, (x, y, d, cid, hd) in zip(env.agents, agents):
                a.x, a.y, a.dir = x, y, type(a.dir)(d)
                a.carrying_shelf = env.shelfs[cid - 1] if cid else None
                a.has_delivered = hd
            env._cur_steps = 0
            env._cur_inactive_steps = 0
            env._recalc_grid()

        init_s = get_state()
        state_to_idx = {init_s: 0}
        idx_to_state = [init_s]
        transitions = {}
        rewards = {}

        q = deque([init_s])
        while q:
            s = q.popleft()
            s_idx = state_to_idx[s]
            for a0, a1 in product(range(5), repeat=2):
                set_state(s)
                _, rews, _, _, _ = env.step([a0, a1])
                ns_sample = get_state()
                shelfs_next, reqs_next, agents_next = ns_sample
                old_reqs = set(s[1])
                new_reqs = set(reqs_next)
                if old_reqs != new_reqs:
                    candidates = [sh.id for sh in env.shelfs if sh.id not in old_reqs]
                    prob = 1.0 / len(candidates)
                    dist = []
                    for cand in candidates:
                        cand_reqs = tuple(
                            cand if rid in (new_reqs - old_reqs) else rid for rid in reqs_next
                        )
                        ns = (shelfs_next, cand_reqs, agents_next)
                        if ns not in state_to_idx:
                            state_to_idx[ns] = len(idx_to_state)
                            idx_to_state.append(ns)
                            q.append(ns)
                        dist.append((prob, state_to_idx[ns]))
                    transitions[(s_idx, a0, a1)] = dist
                else:
                    if ns_sample not in state_to_idx:
                        state_to_idx[ns_sample] = len(idx_to_state)
                        idx_to_state.append(ns_sample)
                        q.append(ns_sample)
                    transitions[(s_idx, a0, a1)] = [(1.0, state_to_idx[ns_sample])]
                rewards[(s_idx, a0, a1)] = float(sum(rews))

        n_nt = len(idx_to_state)
        self.terminal_state = n_nt  # Dummy unreachable terminal state for TabularDynamicsAdapter
        self.num_states = n_nt + 1
        self.nonterminal_states = list(range(n_nt))
        self.P_full = np.zeros((self.num_states, 5, 5, self.num_states), dtype=np.float64)
        self.R_full = np.zeros((self.num_states, 5, 5), dtype=np.float64)
        for s_idx in range(n_nt):
            for a0, a1 in product(range(5), repeat=2):
                for prob, ns_idx in transitions[(s_idx, a0, a1)]:
                    self.P_full[s_idx, a0, a1, ns_idx] += prob
                self.R_full[s_idx, a0, a1] = rewards[(s_idx, a0, a1)]
        for a0, a1 in product(range(5), repeat=2):
            self.P_full[self.terminal_state, a0, a1, self.terminal_state] = 1.0
        self.avail_table = np.ones((self.num_states, 2, 5), dtype=np.int64)


class TabularModelAdapter(TabularDynamicsAdapter):
    """Generic TabularDynamicsAdapter backed by a pre-extracted finite model."""

    def __init__(self, args, model):
        super().__init__(args)
        self.model = model

    def get_num_states(self) -> int:
        return self.model.num_states

    def get_non_terminal_states(self) -> list[int]:
        return self.model.nonterminal_states

    def get_terminal_state(self) -> int:
        return self.model.terminal_state

    def get_initial_state_distribution(self) -> np.ndarray:
        rho = np.zeros((len(self.model.nonterminal_states), 1), dtype=np.float64)
        rho[0, 0] = 1.0
        return rho

    def get_active_agents_per_state(self) -> dict[int, list[int]]:
        return {s: [0, 1] for s in self.model.nonterminal_states}

    def get_policy_inputs(self) -> dict[str, np.ndarray]:
        eye = np.eye(self.model.num_states, dtype=np.float32)
        obs = np.repeat(eye[:, None, :], self.n_agents, axis=1)
        return {
            "state": obs.reshape(self.model.num_states, -1),
            "obs": obs,
            "avail_actions": self.model.avail_table,
        }

    def get_transition_probabilities(self, state_indices: np.ndarray, joint_actions: np.ndarray) -> np.ndarray:
        return self.model.P_full[state_indices, joint_actions[:, 0], joint_actions[:, 1]]


class TabularModelRewardOracle:
    """RewardOracle reading one-hot state encodings from TabularModelAdapter."""

    def __init__(self, model):
        self.model = model

    def evaluate(self, states: th.Tensor, joint_actions: th.Tensor) -> th.Tensor:
        stage_obs = states[:, : self.model.num_states]
        s_idx = stage_obs.argmax(dim=-1).cpu().numpy()
        acts = joint_actions.long().cpu().numpy()
        vals = self.model.R_full[s_idx, acts[:, 0], acts[:, 1]]
        return th.as_tensor(vals, dtype=states.dtype, device=states.device)


# ---------------------------------------------------------------------------
# Environment-agnostic zero-denominator linear system + GEP diagnostic
# ---------------------------------------------------------------------------

def build_linear_system_from_solver(
    solver: LearnabilityPotentialSolver,
    agent: int,
    fix_terminal_zero: bool = True,
) -> tuple[dict[int, tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Build per-state M_s Phi = r_s for `agent` directly from solver operators."""
    rows = solver.rows
    P_nt = solver.P
    if fix_terminal_zero:
        P_full = P_nt
    else:
        p_term = np.maximum(0.0, 1.0 - P_nt.sum(axis=1, keepdims=True))
        P_full = np.hstack([P_nt, p_term])
    n_cols = P_full.shape[1]
    r_vec = solver.r_mmdp[:, 0]

    per_state: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for pos, state in enumerate(solver.nonterminal):
        active = rows.active_agents[state]
        if len(active) == 0 or (len(active) == 1 and active[0] == agent):
            per_state[state] = (np.zeros((0, n_cols)), np.zeros((0,)))
            continue

        block = rows.slices[state]
        actions = rows.actions[state]
        valid_mask = np.ones(len(actions), dtype=bool)
        for col, ag in enumerate(active):
            valid_mask &= solver.availability[pos, ag, actions[:, col]] > 0
        valid_local = np.flatnonzero(valid_mask)
        if len(valid_local) <= 1:
            per_state[state] = (np.zeros((0, n_cols)), np.zeros((0,)))
            continue

        global_indices = np.arange(block.start, block.stop)[valid_local]
        valid_actions = actions[valid_local]
        rows_m, rows_r = [], []

        if agent not in active:
            ref = global_indices[0]
            for idx in global_indices[1:]:
                rows_m.append(solver.gamma * (P_full[idx] - P_full[ref]))
                rows_r.append(r_vec[ref] - r_vec[idx])
        else:
            focal_col = active.index(agent)
            for a_i in np.unique(valid_actions[:, focal_col]):
                sub = global_indices[valid_actions[:, focal_col] == a_i]
                if len(sub) <= 1:
                    continue
                ref = sub[0]
                for idx in sub[1:]:
                    rows_m.append(solver.gamma * (P_full[idx] - P_full[ref]))
                    rows_r.append(r_vec[ref] - r_vec[idx])

        if rows_m:
            per_state[state] = (np.asarray(rows_m, dtype=np.float64), np.asarray(rows_r, dtype=np.float64))
        else:
            per_state[state] = (np.zeros((0, n_cols)), np.zeros((0,)))

    return per_state, P_full


def solve_linear_system(M: np.ndarray, r: np.ndarray, tol: float = TOL) -> dict:
    if M.shape[0] == 0:
        consistent = bool(np.allclose(r, 0.0, atol=tol))
        return {
            "shape": M.shape,
            "rank_M": 0,
            "rank_aug": 0 if consistent else 1,
            "in_col": consistent,
            "phi": np.zeros(M.shape[1], dtype=np.float64),
            "res_l2": 0.0,
            "res_inf": 0.0,
        }
    rank_M = int(np.linalg.matrix_rank(M, tol=tol))
    rank_aug = int(np.linalg.matrix_rank(np.hstack([M, r[:, None]]), tol=tol))
    phi, _, _, _ = np.linalg.lstsq(M, r, rcond=None)
    err = M @ phi - r
    return {
        "shape": M.shape,
        "rank_M": rank_M,
        "rank_aug": rank_aug,
        "in_col": rank_M == rank_aug,
        "phi": phi,
        "res_l2": float(np.linalg.norm(err, 2)),
        "res_inf": float(np.linalg.norm(err, np.inf)),
    }


def evaluate_shaped_variation(
    solver: LearnabilityPotentialSolver,
    agent: int,
    phi: np.ndarray,
    fix_terminal_zero: bool,
) -> tuple[float, float]:
    """Return (max_peer_var, max_ego_var) across all available non-terminal rows."""
    phi_nt = phi[: len(solver.nonterminal)]
    phi_term = 0.0 if fix_terminal_zero else float(phi[-1])
    p_term = np.maximum(0.0, 1.0 - solver.P.sum(axis=1))
    r_bar = solver.r_mmdp[:, 0] + solver.gamma * (solver.P @ phi_nt + p_term * phi_term) - (solver.E @ phi_nt)

    max_peer_var = 0.0
    max_ego_var = 0.0
    for pos, state in enumerate(solver.nonterminal):
        active = solver.rows.active_agents[state]
        if len(active) == 0:
            continue
        block = solver.rows.slices[state]
        actions = solver.rows.actions[state]
        valid_mask = np.ones(len(actions), dtype=bool)
        for col, ag in enumerate(active):
            valid_mask &= solver.availability[pos, ag, actions[:, col]] > 0
        vals = r_bar[block][valid_mask]
        if len(vals) <= 1:
            continue
        v_act = actions[valid_mask]
        if agent not in active:
            max_peer_var = max(max_peer_var, float(vals.max() - vals.min()))
        elif len(active) == 1:
            max_ego_var = max(max_ego_var, float(vals.max() - vals.min()))
        else:
            focal_col = active.index(agent)
            other_cols = [c for c in range(len(active)) if c != focal_col]
            for fixed_other in np.unique(v_act[:, other_cols], axis=0):
                m = np.all(v_act[:, other_cols] == fixed_other, axis=1)
                max_ego_var = max(max_ego_var, float(vals[m].max() - vals[m].min()))
            for a_i in np.unique(v_act[:, focal_col]):
                m = v_act[:, focal_col] == a_i
                max_peer_var = max(max_peer_var, float(vals[m].max() - vals[m].min()))
    return max_peer_var, max_ego_var


def run_diagnostic_on_solver(
    label: str,
    adapter: TabularDynamicsAdapter,
    oracle,
    gamma: float,
    gep_eps: float = 1e-6,
    fix_terminal_zero: bool = True,
):
    solver = LearnabilityPotentialSolver(adapter, oracle, gamma, gep_eps=gep_eps)
    uniform_policy = np.ones((len(solver.nonterminal), adapter.n_agents, adapter.n_actions), dtype=np.float64)
    gep_sol = solver.solve(uniform_policy)

    print("=" * 96)
    print(f"{label} | N={adapter.n_agents}, |S_nt|={len(solver.nonterminal)}, K_eff={len(solver.P)}, gamma={gamma}, fix_term_zero={fix_terminal_zero}")
    print("-" * 96)
    for agent in range(adapter.n_agents):
        per_state, P_full = build_linear_system_from_solver(solver, agent, fix_terminal_zero=fix_terminal_zero)
        n_cols = P_full.shape[1]
        M = np.vstack([per_state[s][0] for s in solver.nonterminal]) if solver.nonterminal else np.zeros((0, n_cols))
        r = np.concatenate([per_state[s][1] for s in solver.nonterminal]) if solver.nonterminal else np.zeros((0,))
        res = solve_linear_system(M, r)

        inconsistent_s = sum(1 for s in solver.nonterminal if not solve_linear_system(*per_state[s])["in_col"])
        peer_var, ego_var = evaluate_shaped_variation(solver, agent, res["phi"], fix_terminal_zero=fix_terminal_zero)

        diag = gep_sol.diagnostics[agent]
        B = gep_sol.matrices.denominator[agent]
        A = gep_sol.matrices.numerator[agent]
        x_gep = np.append(gep_sol.phi[agent, solver.nonterminal], 1.0)
        b_eigs = np.linalg.eigvalsh(B)
        print(
            f"Agent {agent:2d}: M={str(res['shape']):13s} rank=({res['rank_M']:4d},{res['rank_aug']:4d}) "
            f"in_col={str(res['in_col']):5s} ||e||_2={res['res_l2']:.2e} (per_state_fail={inconsistent_s}/{len(solver.nonterminal)}) | "
            f"lstsq(peer_var={peer_var:.2e}, ego_var={ego_var:.4f})"
        )
        print(
            f"          GEP(unif): status={diag['status']:10s} lambda={diag['lambda_max']:.3e} "
            f"x_last={diag['x_last']:.3e} x^T A x={float(x_gep @ A @ x_gep):.3e} "
            f"x^T B x={float(x_gep @ B @ x_gep):.3e} eig(B)=[{b_eigs[0]:.2e}, {b_eigs[1]:.2e}, ..., {b_eigs[-1]:.2e}]"
        )
    print()


def run_suite(args_cli):
    if args_cli.env in {"stage_gate", "all"}:
        n = args_cli.n_agents
        args = SimpleNamespace(
            n_agents=n, n_actions=n, gamma=args_cli.gamma, reward_scalarisation=args_cli.scalarisation,
            env="gymma", env_args={"key": "StageGateMMDP-v0", "n_agents": n, "time_limit": 50},
            dynamics_model="stage_gate_mmdp", tabular_max_rows=max(4096, n * n + 16),
        )
        adapter = build_dynamics_adapter("stage_gate_mmdp", args)
        oracle = build_reward_oracle("stage_gate_mmdp", args)
        run_diagnostic_on_solver(f"StageGateMMDP-v0 (N={n})", adapter, oracle, args_cli.gamma, args_cli.gep_eps, not args_cli.free_terminal)

    if args_cli.env in {"micro_lbf", "all"}:
        for pen in ([0.0, 0.1] if args_cli.env == "all" else [args_cli.lbf_penalty]):
            args = SimpleNamespace(
                n_agents=2, n_actions=6, tabular_max_rows=100000,
                lbf_field_size=(4, 4), lbf_max_num_food=1, lbf_force_coop=True,
                lbf_food_level=2, lbf_penalty=pen, lbf_seed=0, lbf_mask_invalid=True,
            )
            model = MicroLBFTabularModel(args)
            run_diagnostic_on_solver(
                f"Micro-LBF (4x4, 2p, 1 coop food, penalty={pen})",
                TabularModelAdapter(args, model), TabularModelRewardOracle(model),
                args_cli.gamma, args_cli.gep_eps, not args_cli.free_terminal,
            )

    if args_cli.env in {"micro_rware", "all"}:
        args = SimpleNamespace(n_agents=2, n_actions=5, tabular_max_rows=100000, rware_layout="x.gx", rware_req_size=1, rware_seed=0)
        model = MicroRWARETabularModel(args)
        run_diagnostic_on_solver(
            "Micro-RWARE (layout='x.gx', 2ag, req=1, GLOBAL)",
            TabularModelAdapter(args, model), TabularModelRewardOracle(model),
            args_cli.gamma, args_cli.gep_eps, not args_cli.free_terminal,
        )

    if args_cli.env == "custom":
        args = SimpleNamespace(
            n_agents=args_cli.n_agents, n_actions=args_cli.n_actions or args_cli.n_agents,
            gamma=args_cli.gamma, reward_scalarisation=args_cli.scalarisation,
            env="gymma", env_args={"key": args_cli.env_key, "n_agents": args_cli.n_agents, "time_limit": 50},
            dynamics_model=args_cli.dynamics_model, tabular_max_rows=args_cli.tabular_max_rows,
        )
        adapter = build_dynamics_adapter(args_cli.adapter, args)
        oracle = build_reward_oracle(args_cli.oracle, args)
        run_diagnostic_on_solver(
            f"Custom ({args_cli.adapter} / {args_cli.oracle})",
            adapter, oracle, args_cli.gamma, args_cli.gep_eps, not args_cli.free_terminal,
        )


def main():
    parser = argparse.ArgumentParser(description="Unified tabular zero-denominator PBRS diagnostic.")
    parser.add_argument("--env", choices=["all", "stage_gate", "micro_lbf", "micro_rware", "custom"], default="all")
    parser.add_argument("--env-key", default="StageGateMMDP-v0")
    parser.add_argument("--adapter", default="stage_gate_mmdp")
    parser.add_argument("--dynamics-model", default="stage_gate_mmdp")
    parser.add_argument("--oracle", default="stage_gate_mmdp")
    parser.add_argument("--n-agents", type=int, default=16)
    parser.add_argument("--n-actions", type=int, default=None)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gep-eps", type=float, default=1e-6)
    parser.add_argument("--scalarisation", choices=["sum", "mean"], default="sum")
    parser.add_argument("--lbf-penalty", type=float, default=0.0)
    parser.add_argument("--tabular-max-rows", type=int, default=4096)
    parser.add_argument("--free-terminal", action="store_true")
    run_suite(parser.parse_args())


if __name__ == "__main__":
    main()
