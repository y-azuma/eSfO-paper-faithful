# cython: language_level=3, wraparound=False
"""CPU implementation of the independent strict eFAST arc test.

The Python facade validates inputs and owns state. This kernel keeps event
order, IEEE-754 comparisons, and a separate surface for each polarity.
"""

from libc.math cimport isnan
from libc.stdint cimport int64_t, uint8_t


cdef bint _has_arc(double[:, :, :] sae, int64_t p, int64_t x, int64_t y,
                   const int64_t[:, :] offsets, int size, int lo, int hi) except -1:
    cdef double values[20]
    cdef double oldest
    cdef int k, start, length, outside
    for k in range(size):
        values[k] = sae[p, y + offsets[k, 1], x + offsets[k, 0]]
        # NumPy's min/max would propagate any NaN in either part of the ring.
        if isnan(values[k]):
            return False
    for start in range(size):
        oldest = values[start]
        for length in range(1, hi + 1):
            k = (start + length - 1) % size
            if values[k] < oldest:
                oldest = values[k]
            if length < lo:
                continue
            for outside in range(length, size):
                if values[(start + outside) % size] >= oldest:
                    break
            else:
                return True
    return False


def detect_validated(const double[:] t, const int64_t[:] x,
                     const int64_t[:] y, const int64_t[:] p,
                     const int64_t[:, :] inner, const int64_t[:, :] outer,
                     int inner_lo, int inner_hi, int outer_lo, int outer_hi,
                     double[:, :, :] sae, uint8_t[:] mask):
    """Consume facade-validated arrays and mutate the existing SAE in place."""
    cdef Py_ssize_t i
    cdef int64_t px, py, polarity
    cdef Py_ssize_t width = sae.shape[2], height = sae.shape[1]
    for i in range(t.shape[0]):
        px, py, polarity = x[i], y[i], p[i]
        sae[polarity, py, px] = t[i]
        if px < 4 or px >= width - 4 or py < 4 or py >= height - 4:
            mask[i] = 0
            continue
        mask[i] = (
            _has_arc(sae, polarity, px, py, inner, 16, inner_lo, inner_hi)
            and _has_arc(sae, polarity, px, py, outer, 20, outer_lo, outer_hi)
        )
