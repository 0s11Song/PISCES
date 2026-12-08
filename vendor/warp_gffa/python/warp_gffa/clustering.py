import numpy as np


def cluster1d(x, r: float, already_sorted: bool = False):
    x = np.asarray(x)
    if len(x) == 0:
        return []

    if not already_sorted:
        indices = x.argsort()
        diff = np.diff(x[indices])
    else:
        indices = np.arange(len(x))
        diff = np.diff(x)

    ibreaks = np.where(np.abs(diff) > r)[0]
    if len(ibreaks) == 0:
        return [indices]

    ibounds = np.concatenate(([0], ibreaks + 1, [len(x)]))
    clusters = [indices[start:end] for start, end in zip(ibounds[:-1], ibounds[1:])]
    return clusters
