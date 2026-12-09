"""Loop kernels shared by the Numba and Pythran backends (``_kernels.pyx`` is the Cython twin).

Plain Python over NumPy arrays, in the subset both compilers accept. Numba compiles these functions
as they are (``prange`` loops run in parallel); the Pythran backend compiles this file ahead of
time with ``prange`` replaced by ``range``. Without either compiler they still run, slowly, which
the tests use to check the algorithms on small inputs.

Layout: ``x`` is a C-contiguous 2-D array (rows, n); kernels work along axis 1. Each row is cut
into ``nchunk`` chunks, and the ``rows * nchunk`` tasks of the ``prange`` loop are independent.
Accumulation is in float64 for float32 input too. Counts are float64 arrays (exact below 2**53).
"""

import numpy as np

# -- numba prange (the Pythran backend removes this block) --
try:
    from numba import prange
except ImportError:  # pragma: no cover - without Numba the kernels run as plain Python
    prange = range
# -- end numba prange --


def sum_partials(x, nchunk, skipnan, sums, counts):
    """Per chunk: sum and count of the values (NaNs skipped when ``skipnan``, else they propagate)."""
    rows = x.shape[0]
    n = x.shape[1]
    csize = (n + nchunk - 1) // nchunk
    for t in prange(rows * nchunk):
        r = t // nchunk
        c = t % nchunk
        start = c * csize
        stop = min(n, start + csize)
        s = 0.0
        k = 0.0
        for i in range(start, stop):
            v = x[r, i]
            if v == v or not skipnan:
                s += v
                k += 1.0
        sums[r, c] = s
        counts[r, c] = k


def moment_partials(x, nchunk, skipnan, counts, means, m2s):
    """Per chunk: count, mean and sum of squared deviations (Welford's update)."""
    rows = x.shape[0]
    n = x.shape[1]
    csize = (n + nchunk - 1) // nchunk
    for t in prange(rows * nchunk):
        r = t // nchunk
        c = t % nchunk
        start = c * csize
        stop = min(n, start + csize)
        k = 0.0
        mean = 0.0
        m2 = 0.0
        for i in range(start, stop):
            v = x[r, i]
            if v == v or not skipnan:
                k += 1.0
                d = v - mean
                mean += d / k
                m2 += d * (v - mean)
        counts[r, c] = k
        means[r, c] = mean
        m2s[r, c] = m2


def minmax_partials(x, nchunk, skipnan, find_max, values, counts):
    """Per chunk: minimum (or maximum) and count of the non-NaN values; a NaN is the result of a
    chunk that contains one unless ``skipnan``."""
    rows = x.shape[0]
    n = x.shape[1]
    csize = (n + nchunk - 1) // nchunk
    for t in prange(rows * nchunk):
        r = t // nchunk
        c = t % nchunk
        start = c * csize
        stop = min(n, start + csize)
        m = -np.inf if find_max else np.inf
        k = 0.0
        for i in range(start, stop):
            v = x[r, i]
            if v == v:
                k += 1.0
                if find_max:
                    if v > m:
                        m = v
                elif v < m:
                    m = v
            elif not skipnan:
                m = np.nan
                k += 1.0
                break
        values[r, c] = m
        counts[r, c] = k


def move_sum(x, w, min_count, nchunk, out, mean):
    """Trailing moving sum (or mean) over ``w`` values, NaNs skipped; NaN below ``min_count`` values."""
    rows = x.shape[0]
    n = x.shape[1]
    csize = (n + nchunk - 1) // nchunk
    for t in prange(rows * nchunk):
        r = t // nchunk
        start = (t % nchunk) * csize
        stop = min(n, start + csize)
        begin = max(0, start - w + 1)
        s = 0.0
        k = 0
        for i in range(begin, stop):
            v = x[r, i]
            if v == v:
                s += v
                k += 1
            if i - w >= begin:
                old = x[r, i - w]
                if old == old:
                    s -= old
                    k -= 1
            if i >= start:
                if k >= min_count:
                    out[r, i] = s / k if mean else s
                else:
                    out[r, i] = np.nan


def move_var(x, w, min_count, ddof, nchunk, out, std):
    """Trailing moving variance (or standard deviation): Welford's update with removal."""
    rows = x.shape[0]
    n = x.shape[1]
    csize = (n + nchunk - 1) // nchunk
    for t in prange(rows * nchunk):
        r = t // nchunk
        start = (t % nchunk) * csize
        stop = min(n, start + csize)
        begin = max(0, start - w + 1)
        k = 0
        mean = 0.0
        m2 = 0.0
        for i in range(begin, stop):
            v = x[r, i]
            if v == v:
                k += 1
                d = v - mean
                mean += d / k
                m2 += d * (v - mean)
            if i - w >= begin:
                old = x[r, i - w]
                if old == old:
                    k -= 1
                    if k > 0:
                        d = old - mean
                        mean -= d / k
                        m2 -= d * (old - mean)
                    else:
                        mean = 0.0
                        m2 = 0.0
            if m2 < 0.0:
                m2 = 0.0
            if i >= start:
                if k >= min_count and k > ddof:
                    var = m2 / (k - ddof)
                    out[r, i] = np.sqrt(var) if std else var
                else:
                    out[r, i] = np.nan


def move_minmax(x, w, min_count, nchunk, out, find_max):
    """Trailing moving minimum (or maximum) with a monotonic queue: O(n) whatever ``w``."""
    rows = x.shape[0]
    n = x.shape[1]
    csize = (n + nchunk - 1) // nchunk
    cap = w + 1
    for t in prange(rows * nchunk):
        r = t // nchunk
        start = (t % nchunk) * csize
        stop = min(n, start + csize)
        begin = max(0, start - w + 1)
        queue = np.empty(cap, np.int64)
        head = 0
        size = 0
        k = 0
        for i in range(begin, stop):
            v = x[r, i]
            if v == v:
                k += 1
                while size > 0:
                    last = x[r, queue[(head + size - 1) % cap]]
                    if (last <= v) if find_max else (last >= v):
                        size -= 1
                    else:
                        break
                queue[(head + size) % cap] = i
                size += 1
            if i - w >= begin:
                old = x[r, i - w]
                if old == old:
                    k -= 1
            while size > 0 and queue[head] <= i - w:
                head = (head + 1) % cap
                size -= 1
            if i >= start:
                if k >= min_count and size > 0:
                    out[r, i] = x[r, queue[head]]
                else:
                    out[r, i] = np.nan
