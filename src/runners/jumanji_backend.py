"""One native Jumanji batch for ParallelRunner."""

from envs.jumanji_wrapper import CleanerBatch
from .batch_backend import BatchBackend


class JumanjiBackend(BatchBackend):
    def __init__(self, args):
        super().__init__(args, CleanerBatch)
