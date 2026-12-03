"""Compare one final.npz snapshot to exact solutions under its frozen policy."""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from utils.dynamics_adapters.micro_lbf import MicroLBFAdapter
from utils.learnability_pbrs import LearnabilityPotentialSolver
from utils.reward_oracles.micro_lbf import MicroLBFRewardOracle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    data = np.load(parser.parse_args().snapshot)
    args = SimpleNamespace(n_agents=2, n_actions=6, tabular_max_rows=8192,
                           reward_scalarisation="sum",
                           env_args=dict(key="Foraging-micro-4x4-2p-1f-coop-v3", time_limit=50))
    adapter = MicroLBFAdapter(args)
    for eps in (1e-6, 1e-4, 1e-3):
        solver = LearnabilityPotentialSolver(adapter, MicroLBFRewardOracle(args), float(data["gamma"]), eps)
        solution = solver.solve(data["policy"])
        m = solution.matrices
        for i, reference in enumerate(solution.phi[:, :-1]):
            phi = data["phi"][i, :-1] if "phi" in data else reference
            delta = phi - reference
            result = dict(agent=i, epsilon=eps, exact_abs_max=float(abs(reference).max()),
                          phi_rmse=float(np.sqrt(np.average(delta**2, weights=m.state_occupancy.ravel()))),
                          shaped_reward_rmse=float(np.sqrt(np.average((solver.L @ delta)**2,
                                                                      weights=m.action_occupancy.ravel()))))
            for name, potential in (("fitted", phi), ("exact", reference)):
                x = np.append(potential, 1.)
                denominator = float(x @ m.denominator[i] @ x)
                result[name+"_denominator"] = denominator
                result[name+"_ratio"] = float(x @ m.numerator[i] @ x / denominator) if denominator > 0 else None
            print(json.dumps(result))


if __name__ == "__main__":
    main()
