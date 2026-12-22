import numpy as np
from pyod.models.combination import (aom, average, majority_vote, maximization,
                                     median, moa)
from sklearn.utils import shuffle

from common import save


def generate():
    rng = np.random.RandomState(0)
    scores = rng.randn(30, 6)
    scores8 = rng.randn(20, 8)
    labels = rng.randint(0, 2, size=(25, 5))
    labels3 = rng.randint(0, 3, size=(25, 4))
    w = np.array([[1.0, 2.0, 0.5, 3.0, 1.5, 0.25]])
    lw = np.array([[0.5, 2.0, 1.0, 1.0, 0.7]])
    save(
        "combination",
        scores=scores,
        scores8=scores8,
        labels=labels,
        labels3=labels3,
        weights=w[0],
        label_weights=lw[0],
        average=average(scores),
        average_weighted=average(scores, w),
        maximization=maximization(scores),
        median=median(scores),
        median8=median(scores8),
        majority_vote=majority_vote(labels),
        majority_vote_weighted=majority_vote(labels, lw),
        majority_vote3=majority_vote(labels3),
        # one detector per bucket: no randomness
        aom_full=aom(scores, n_buckets=6),
        moa_full=moa(scores, n_buckets=6),
        # static buckets from a known permutation
        aom_static=aom(scores8, n_buckets=4, random_state=7),
        moa_static=moa(scores8, n_buckets=2, random_state=7),
        perm8=shuffle(list(range(8)), random_state=7),
    )
