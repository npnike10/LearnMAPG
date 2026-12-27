"""Read-only status on simulated Linux process trees."""

import pytest

from tuning import machine_status


@pytest.mark.parametrize("managed", [True, False])
def test_live_counts_each_seed_and_rate_once(tmp_path, monkeypatch, managed):
    processes = []

    def process(pid, parent, argv, **env):
        path = tmp_path / str(pid)
        path.mkdir()
        (path / "cmdline").write_text("\0".join(argv))
        (path / "status").write_text(f"PPid:\t{parent}\n")
        (path / "environ").write_text("CUDA_VISIBLE_DEVICES=0\0" + "\0".join(
            f"{key}={value}" for key, value in env.items()))
        processes.append((path, tmp_path))

    process(10, 1, ["python", "-m", "wandb", "agent", "team/Marginal-Rewards/abc"])
    process(11, 10, ["python", "-m", "tuning.wrapper"], WANDB_SWEEP_ID="abc")
    for pid, run_id, steps in ((100, "one", 120), (200, "two", 240)):
        env = dict(WANDB_RUN_ID=run_id, WANDB_JOB_TYPE="tuning-seed")
        if managed:
            env["TUNING_SWEEP_ID"] = "abc"
        argv = ["python", "src/main.py", "--config=mappo", "--env-config=gymma"]
        process(pid, 11, argv, **env)
        for child in range(pid + 1, pid + 11):
            process(child, pid, argv, **env)
        files = tmp_path / "wandb" / f"run-20261227-{run_id}" / "files"
        files.mkdir(parents=True)
        (files / "output.log").write_text(
            "[INFO 12:00:00] Recent Stats | t_env: 0\n"
            f"[INFO 12:00:02] Recent Stats | t_env: {steps}\n")

    # Process enumeration can encounter a forked worker before the trainer.
    monkeypatch.setattr(machine_status, "processes", lambda: reversed(processes))
    rows = machine_status.live()
    assert set(rows) == {("abc", "0")}
    row = rows["abc", "0"]
    assert (row["agents"], row["seeds"], row["task"]) == (1, 2, "mappo gymma")
    assert sorted(row["rates"]) == [60, 120]
