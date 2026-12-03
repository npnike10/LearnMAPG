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
