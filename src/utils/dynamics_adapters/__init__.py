"""Dynamics/structure registry, separate from the unchanged reward oracles."""

from .base import TabularDynamicsAdapter
from .micro_lbf import MicroLBFAdapter
from .full_enumeration import FullEnumerationDynamicsAdapter
from .stage_gate_mmdp import StageGateMMDPDynamicsAdapter


def _full_enumeration(args):
    name = getattr(args, "dynamics_model", None)
    if not name or name == "full_enumeration":
        raise ValueError("full_enumeration requires a registered dynamics_model other than itself.")
    return FullEnumerationDynamicsAdapter(args, build_dynamics_adapter(name, args))


REGISTRY = {
    "micro_lbf": MicroLBFAdapter,
    "stage_gate_mmdp": StageGateMMDPDynamicsAdapter,
    "full_enumeration": _full_enumeration,
}


def build_dynamics_adapter(name, args):
    if name not in REGISTRY:
        raise ValueError(f"Unknown dynamics adapter {name!r}. Available: {', '.join(sorted(REGISTRY))}")
    return REGISTRY[name](args)


__all__ = ["TabularDynamicsAdapter", "FullEnumerationDynamicsAdapter",
           "StageGateMMDPDynamicsAdapter", "build_dynamics_adapter", "REGISTRY"]
