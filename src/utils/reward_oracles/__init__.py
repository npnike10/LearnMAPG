"""Ground-truth reward oracles used by algorithms that need counterfactual rewards."""

from .micro_lbf import MicroLBFRewardOracle
from .n_step_matrix_game import NStepMatrixGameRewardOracle
from .stage_gate_mmdp import StageGateMMDPRewardOracle


REGISTRY = {
    "micro_lbf": MicroLBFRewardOracle,
    "n_step_matrix_game": NStepMatrixGameRewardOracle,
    "stage_gate_mmdp": StageGateMMDPRewardOracle,
}


def build_reward_oracle(name, args):
    if name in {"rware", "lbf"}:
        from utils.neural_reward_oracles import ContextRewardOracle
        spec = getattr(args, "reward_oracle_spec", None)
        if not spec or spec.get("kind") != name:
            raise ValueError(f"{name.upper()} reward oracle requires matching reward_oracle_context; enable env_args.neural_reward_context.")
        return ContextRewardOracle(args)
    try:
        return REGISTRY[name](args)
    except KeyError as exc:
        available = ", ".join(sorted(REGISTRY))
        raise ValueError(
            f"Unknown ground-truth reward oracle '{name}'. Available: {available}"
        ) from exc


def build_replay_reward_evaluator(args):
    """Bind the configured team-reward oracle to pre-action rollout rows."""
    name = args.ground_truth_reward_oracle
    if name == "lbf":
        from utils.lbf_ground_truth_reward import calculate_exact_lbf_common_reward_batch

        def evaluate_lbf(batch, episode, time, actions):
            total = calculate_exact_lbf_common_reward_batch(
                batch["lbf_field"][episode, time], args.lbf_field_shape,
                batch["lbf_agent_positions"][episode, time], batch["lbf_agent_levels"][episode, time],
                actions, batch["lbf_food_spawned"][episode, time],
                penalty=args.lbf_reward_penalty, normalize_reward=args.lbf_normalize_reward,
            ).squeeze(-1)
            return total / args.n_agents if args.reward_scalarisation == "mean" else total

        return evaluate_lbf

    oracle = build_reward_oracle(name, args)

    def evaluate(batch, episode, time, actions):
        states = batch["state"][episode, time]
        if getattr(oracle, "requires_context", False):
            return oracle.evaluate(states, actions, batch["reward_oracle_context"][episode, time])
        return oracle.evaluate(states, actions)

    return evaluate
