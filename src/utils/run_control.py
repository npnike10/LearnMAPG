"""Opt-in absolute evaluation schedule for paper runs and their tuning prefixes."""

import json
import math
import os
import socket


class RunControl:
    """Keep the learner's reference horizon intact while controlling collection."""

    def __init__(self, interval, channel, replies):
        self._interval = interval
        self._channel = channel
        self._replies = replies
        self._index = 0
        self._last = 40 if channel is None else 20
        self.limit = self._last * interval

    @classmethod
    def from_env(cls, args, resources):
        """Take ownership of a tuning socket, if supplied, for this run only."""
        intervals = os.environ.get("EPYMARL_EVAL_INTERVALS")
        fd = os.environ.get("EPYMARL_CONTROL_FD")
        if intervals is None and fd is None:
            return None
        if intervals != "40":
            raise ValueError("Run control requires EPYMARL_EVAL_INTERVALS=40")
        if not isinstance(args.t_max, int) or args.t_max <= 0 or args.t_max % 40:
            raise ValueError("t_max must be a positive integer divisible by 40")
        if args.test_interval != args.t_max // 40 or not (args.test_initial and args.test_final):
            raise ValueError("Require test_interval=t_max/40, test_initial and test_final")
        if args.test_nepisode != 100 or args.batch_size_run != 10 or not args.common_reward:
            raise ValueError("Require 100 common-reward episodes in batches of 10")
        if getattr(args, "checkpoint_path", "") or getattr(args, "evaluate", False):
            raise ValueError("Run control requires training from step zero")

        if fd is None:
            return cls(args.test_interval, None, None)
        if not fd.isdecimal() or int(fd) < 3:
            raise ValueError("Invalid EPYMARL_CONTROL_FD")
        channel = resources.enter_context(socket.socket(fileno=int(fd)))
        if channel.family != socket.AF_UNIX or channel.type != socket.SOCK_STREAM:
            raise ValueError("EPYMARL_CONTROL_FD must be a local stream socket")
        channel.set_inheritable(False)
        return cls(args.test_interval, channel, resources.enter_context(channel.makefile("rb")))

    def due(self, t_env):
        """Use the scheduled step as the origin, even if a rollout finished late."""
        if self._index > self._last:
            return False
        target = self._index * self._interval
        if t_env >= target + self._interval or (self._index == 0 and t_env > 0):
            raise RuntimeError(f"Skipped evaluation at step {target}, reached {t_env}")
        return t_env >= target

    def evaluated(self, t_env, logger):
        """Report a complete evaluation. Only the two pruning points need a reply."""
        if not self.due(t_env):
            raise RuntimeError(f"Unexpected evaluation at step {t_env}")
        history = logger.stats.get("test_return_mean")
        if not history or history[-1][0] != t_env:
            raise RuntimeError(f"Missing test_return_mean at step {t_env}")
        if len(history) > 1 and history[-2][0] == t_env:
            raise RuntimeError(f"Duplicate test_return_mean at step {t_env}")
        value = float(history[-1][1])
        if not math.isfinite(value):
            raise ValueError(f"Nonfinite test_return_mean at step {t_env}")

        index = self._index
        self._index += 1
        if self._channel is not None:
            event = {"index": index, "step": int(t_env), "value": value}
            self._channel.sendall((json.dumps(event) + "\n").encode("ascii"))
            if index in (5, 10):
                reply = self._replies.readline(10)
                if reply == b"prune\n":
                    self._index = self._last + 1
                    return False
                if reply != b"continue\n":
                    raise RuntimeError(f"Missing or invalid decision at step {t_env}: {reply!r}")
        return True
