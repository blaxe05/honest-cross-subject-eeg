"""Subject-stratified batch sampling for IRM-style environment training.

The IRM penalty (Contribution C1) estimates, *within each mini-batch*, the
risk gradient of every subject-environment. That estimate is only meaningful
when each batch contains several subjects, each with enough samples. A plain
shuffled ``DataLoader`` gives batches whose subject composition is random and
often dominated by one subject.

:class:`SubjectStratifiedBatchSampler` is a **P×K sampler** (borrowed from
deep metric learning): each batch is built from ``P`` distinct subjects with
``K`` samples each (``P = subjects_per_batch``, ``K = batch_size // P``). This
guarantees a fixed, balanced multi-environment composition every batch.
"""

from __future__ import annotations

import numpy as np
from torch.utils.data import Sampler


class SubjectStratifiedBatchSampler(Sampler):
    """Yield batches of ``P`` subjects × ``K`` samples for IRM training.

    Parameters
    ----------
    subject_ids : array-like
        Subject id per sample, aligned to the dataset/subset this sampler
        indexes (length ``N``). The yielded indices are positions ``0..N-1``
        into that same dataset/subset.
    batch_size : int
        Target batch size. The realised batch size is
        ``subjects_per_batch * (batch_size // subjects_per_batch)``.
    subjects_per_batch : int
        Number of distinct subjects (environments) per batch ``P``. Clamped
        to the number of available subjects.
    seed : int
        Seed for the internal RNG. The RNG state advances across epochs, so
        successive epochs see different batches while staying reproducible
        for a given seed.
    num_batches : int or None
        Batches per epoch. Defaults to ``N // realised_batch_size`` so one
        epoch covers roughly the whole training set once.

    Notes
    -----
    Samples are drawn *with replacement* only for a subject that has fewer
    than ``K`` samples in a batch; otherwise without replacement within the
    batch. This keeps every batch full and balanced.
    """

    def __init__(
        self,
        subject_ids,
        batch_size: int,
        subjects_per_batch: int = 8,
        seed: int = 0,
        num_batches: int | None = None,
    ) -> None:
        self.subject_ids = np.asarray(subject_ids)
        self.unique_subjects = np.unique(self.subject_ids)

        self.subjects_per_batch = int(min(subjects_per_batch, len(self.unique_subjects)))
        self.samples_per_subject = max(1, batch_size // self.subjects_per_batch)
        self.batch_size = self.subjects_per_batch * self.samples_per_subject

        self.by_subject: dict[int, np.ndarray] = {
            int(s): np.where(self.subject_ids == s)[0] for s in self.unique_subjects
        }
        self.rng = np.random.RandomState(seed)

        if num_batches is None:
            num_batches = len(self.subject_ids) // self.batch_size
        self.num_batches = max(1, int(num_batches))

    def __len__(self) -> int:
        return self.num_batches

    def __iter__(self):
        for _ in range(self.num_batches):
            chosen = self.rng.choice(
                self.unique_subjects, size=self.subjects_per_batch, replace=False
            )
            batch: list[int] = []
            for s in chosen:
                idx = self.by_subject[int(s)]
                replace = len(idx) < self.samples_per_subject
                picks = self.rng.choice(
                    idx, size=self.samples_per_subject, replace=replace
                )
                batch.extend(int(i) for i in picks)
            yield batch
