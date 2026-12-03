"""Optional CPU process pool for deterministic, row-independent reward oracles."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import pickle
import signal

import numpy as np
import torch as th


_worker_oracle = None


def _initialize_oracle_worker(oracle):
    global _worker_oracle
    # The learner handles Ctrl-C and closes its pool. Workers never use CUDA.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    th.set_num_threads(1)
    _worker_oracle = oracle


def _evaluate_oracle_rows(states, actions, context):
    with th.no_grad():
        states, actions = th.from_numpy(states), th.from_numpy(actions)
        rewards = (_worker_oracle.evaluate(states, actions, th.from_numpy(context))
                   if context is not None else _worker_oracle.evaluate(states, actions))
        if rewards.shape != (len(states),):
            raise ValueError('Reward oracle must return one scalar per query row.')
        return rewards.detach().cpu().numpy()


class RewardOracleExecutor:
    """Serial by default; parallel mode requires a picklable, CPU-capable oracle.

    Oracle rows must be deterministic and independent of batch composition.
    Only the oracle is copied to workers; no policy, model or live env is sent.
    """

    def __init__(self, oracle, workers=0, chunk_size=1024):
        if type(workers) is not int or workers < 0:
            raise ValueError('reward_oracle_workers must be a nonnegative integer.')
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError('reward_oracle_chunk_size must be a positive integer.')
        if workers:
            try:
                pickle.dumps(oracle)
            except Exception as exc:
                raise ValueError('Parallel reward oracle must be picklable; use reward_oracle_workers=0 for serial evaluation.') from exc
        self.oracle, self.workers, self.chunk_size = oracle, workers, chunk_size
        self._pool = None
        self._closed = False

    @th.no_grad()
    def evaluate(self, states, actions, context=None):
        if self._closed:
            raise RuntimeError('Reward oracle executor is closed.')
        if not self.workers:
            return (self.oracle.evaluate(states, actions, context) if context is not None
                    else self.oracle.evaluate(states, actions))
        if not len(states):
            return states.new_empty(0)
        if self._pool is None:
            self._pool = ProcessPoolExecutor(
                max_workers=self.workers, mp_context=mp.get_context('spawn'),
                initializer=_initialize_oracle_worker, initargs=(self.oracle,))
        arrays = [x.detach().cpu().numpy() if x is not None else None
                  for x in (states, actions, context)]
        futures = []
        try:
            for start in range(0, len(states), self.chunk_size):
                end = start + self.chunk_size
                futures.append(self._pool.submit(
                    _evaluate_oracle_rows, arrays[0][start:end], arrays[1][start:end],
                    arrays[2][start:end] if arrays[2] is not None else None))
            # Submission order, rather than completion order, preserves alignment.
            result = np.concatenate([future.result() for future in futures])
        except BaseException:
            for future in futures:
                future.cancel()
            self.close()
            raise
        return th.as_tensor(result, device=states.device, dtype=states.dtype)

    def close(self):
        self._closed = True
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
