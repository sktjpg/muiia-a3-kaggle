import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin


def _entropy(counts):
    total = counts.sum()
    if total == 0:
        return 0.0
    p = counts[counts > 0] / total
    return float(-(p * np.log2(p)).sum())


def _mdlp_cuts(x, y, n_classes, min_size=1):
    order = np.argsort(x, kind="mergesort")
    xs, ys = x[order], y[order]
    cuts = []
    stack = [(0, len(xs))]
    while stack:
        lo, hi = stack.pop()
        seg_x, seg_y = xs[lo:hi], ys[lo:hi]
        n = hi - lo
        if n < 2 * min_size:
            continue
        onehot = np.eye(n_classes)[seg_y]
        left = np.cumsum(onehot, axis=0)
        total = left[-1]
        boundaries = np.nonzero(seg_x[1:] != seg_x[:-1])[0]
        if boundaries.size == 0:
            continue
        h_s = _entropy(total)
        best = None
        for i in boundaries:
            n1 = i + 1
            lc, rc = left[i], total - left[i]
            e = (n1 * _entropy(lc) + (n - n1) * _entropy(rc)) / n
            if best is None or e < best[0]:
                best = (e, i, lc, rc)
        e, i, lc, rc = best
        gain = h_s - e
        k = np.count_nonzero(total)
        k1, k2 = np.count_nonzero(lc), np.count_nonzero(rc)
        delta = np.log2(3**k - 2) - (k * h_s - k1 * _entropy(lc) - k2 * _entropy(rc))
        if gain > (np.log2(n - 1) + delta) / n:
            cuts.append((seg_x[i] + seg_x[i + 1]) / 2.0)
            stack.append((lo, lo + i + 1))
            stack.append((lo + i + 1, hi))
    return np.sort(np.array(cuts))


class MDLPDiscretizer(BaseEstimator, TransformerMixin):
    def __init__(self, columns=None):
        self.columns = columns

    def fit(self, X, y):
        arr = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        cols = range(arr.shape[1]) if self.columns is None else self.columns
        self.cuts_ = {j: _mdlp_cuts(arr[:, j], y, int(y.max()) + 1) for j in cols}
        return self

    def transform(self, X):
        arr = np.asarray(X, dtype=float).copy()
        for j, cuts in self.cuts_.items():
            arr[:, j] = np.searchsorted(cuts, arr[:, j], side="right")
        return arr
