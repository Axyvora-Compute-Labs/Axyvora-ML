# cython: language_level=3, boundscheck=False, wraparound=False, cdivision=True, initializedcheck=False
"""Cython twin of _kernels.py: the same functions and results, compiled to C with typed memoryviews.

The loops release the GIL and run serially (Cython's parallel loops need OpenMP, which not every
compiler ships with, Apple's clang among them). Built on first use by axyvora.numeric.cython_backend.
"""

from libc.math cimport NAN, INFINITY, sqrt
from libc.stdlib cimport free, malloc

ctypedef fused floating:
    float
    double


def sum_partials(const floating[:, ::1] x, Py_ssize_t nchunk, bint skipnan, double[:, ::1] sums,
                 double[:, ::1] counts):
    cdef Py_ssize_t rows = x.shape[0], n = x.shape[1], csize = (n + nchunk - 1) // nchunk
    cdef Py_ssize_t t, r, c, i, start, stop
    cdef double s, k, v
    with nogil:
        for t in range(rows * nchunk):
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


def moment_partials(const floating[:, ::1] x, Py_ssize_t nchunk, bint skipnan, double[:, ::1] counts,
                    double[:, ::1] means, double[:, ::1] m2s):
    cdef Py_ssize_t rows = x.shape[0], n = x.shape[1], csize = (n + nchunk - 1) // nchunk
    cdef Py_ssize_t t, r, c, i, start, stop
    cdef double k, mean, m2, v, d
    with nogil:
        for t in range(rows * nchunk):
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


def minmax_partials(const floating[:, ::1] x, Py_ssize_t nchunk, bint skipnan, bint find_max,
                    double[:, ::1] values, double[:, ::1] counts):
    cdef Py_ssize_t rows = x.shape[0], n = x.shape[1], csize = (n + nchunk - 1) // nchunk
    cdef Py_ssize_t t, r, c, i, start, stop
    cdef double m, k, v
    with nogil:
        for t in range(rows * nchunk):
            r = t // nchunk
            c = t % nchunk
            start = c * csize
            stop = min(n, start + csize)
            m = -INFINITY if find_max else INFINITY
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
                    m = NAN
                    k += 1.0
                    break
            values[r, c] = m
            counts[r, c] = k


def move_sum(const floating[:, ::1] x, Py_ssize_t w, Py_ssize_t min_count, Py_ssize_t nchunk,
             floating[:, ::1] out, bint mean):
    cdef Py_ssize_t rows = x.shape[0], n = x.shape[1], csize = (n + nchunk - 1) // nchunk
    cdef Py_ssize_t t, r, i, start, stop, begin, k
    cdef double s, v, old
    with nogil:
        for t in range(rows * nchunk):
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
                        out[r, i] = <floating>(s / k if mean else s)
                    else:
                        out[r, i] = <floating>NAN


def move_var(const floating[:, ::1] x, Py_ssize_t w, Py_ssize_t min_count, Py_ssize_t ddof, Py_ssize_t nchunk,
             floating[:, ::1] out, bint std):
    cdef Py_ssize_t rows = x.shape[0], n = x.shape[1], csize = (n + nchunk - 1) // nchunk
    cdef Py_ssize_t t, r, i, start, stop, begin, k
    cdef double mean, m2, v, d, old, var
    with nogil:
        for t in range(rows * nchunk):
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
                        out[r, i] = <floating>(sqrt(var) if std else var)
                    else:
                        out[r, i] = <floating>NAN


def move_minmax(const floating[:, ::1] x, Py_ssize_t w, Py_ssize_t min_count, Py_ssize_t nchunk,
                floating[:, ::1] out, bint find_max):
    cdef Py_ssize_t rows = x.shape[0], n = x.shape[1], csize = (n + nchunk - 1) // nchunk
    cdef Py_ssize_t cap = w + 1
    cdef Py_ssize_t t, r, i, start, stop, begin, k, head, size
    cdef double v, last, old
    cdef Py_ssize_t* queue = <Py_ssize_t*> malloc(cap * sizeof(Py_ssize_t))
    if queue == NULL:
        raise MemoryError()
    try:
        with nogil:
            for t in range(rows * nchunk):
                r = t // nchunk
                start = (t % nchunk) * csize
                stop = min(n, start + csize)
                begin = max(0, start - w + 1)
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
                            out[r, i] = <floating>NAN
    finally:
        free(queue)
