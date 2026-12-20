"""Copy selected rows of a native VMAS simulator for counterfactual steps."""

from copy import deepcopy

import torch
from torch.distributions import Distribution
from vmas.simulator.core import TorchVectorizedObject
from vmas.simulator.scenario import BaseScenario


def tensor_fork(env, schema, copies=1, *, rows=None):
    """Copy complete pre-action worlds, repeating them or selecting arbitrary rows.

    A stepped simulator with a different world count identifies per-world tensors,
    even when the rollout size happens to match a static dimension such as x/y.
    Preserve aliases (e.g. references to goals) through deepcopy's memo.
    """
    batch = env.num_envs
    if batch == schema.num_envs:
        raise ValueError("The VMAS shape reference needs a different batch size")
    if rows is None:
        rows = torch.arange(batch, device=env.device).repeat_interleave(copies)
    memo = {}
    seen = set()
    vector_objects = []
    distributions = []

    def visit(value, reference):
        ident = id(value)
        if ident in seen or value is None:
            return
        seen.add(ident)
        if isinstance(value, torch.Tensor):
            if value.ndim and value.shape[0] == batch:
                if not isinstance(reference, torch.Tensor):
                    raise ValueError(f"Missing VMAS reference tensor for {value.shape}")
                if reference.shape == (schema.num_envs, *value.shape[1:]):
                    memo[ident] = value.index_select(0, rows)
                elif reference.shape != value.shape:
                    raise ValueError(f"Unknown VMAS tensor layout {value.shape}, {reference.shape}")
        elif isinstance(value, (list, tuple)):
            for i, item in enumerate(value):
                visit(item, reference[i] if reference is not None and i < len(reference) else None)
        elif isinstance(value, dict):
            # VMAS uses entity objects as keys in its force and torque maps.
            named = {getattr(k, "name", k): v for k, v in (reference or {}).items()}
            for key, item in value.items():
                visit(item, named.get(getattr(key, "name", key)))
        elif (isinstance(value, (BaseScenario, Distribution))
              or type(value).__module__.startswith("vmas.")) and hasattr(value, "__dict__"):
            if isinstance(value, TorchVectorizedObject):
                vector_objects.append(value)
            if isinstance(value, Distribution) and value.batch_shape[:1] == (batch,):
                if reference.batch_shape[:1] != (schema.num_envs,):
                    raise ValueError("Unknown VMAS distribution layout")
                distributions.append(value)
            for key, item in vars(value).items():
                visit(item, getattr(reference, key, None))

    visit(env, schema)
    fork = deepcopy(env, memo)
    for obj in vector_objects:
        memo[id(obj)]._batch_dim = len(rows)
    for distribution in distributions:
        memo[id(distribution)]._batch_shape = torch.Size([len(rows), *distribution.batch_shape[1:]])
    fork.num_envs = len(rows)
    return fork
