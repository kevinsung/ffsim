# This code is a Qiskit project.
#
# (C) Copyright IBM 2026.
#
# This code is licensed under the Apache License, Version 2.0. You may
# obtain a copy of this license in the LICENSE.txt file in the root directory
# of this source tree or at http://www.apache.org/licenses/LICENSE-2.0.
#
# Any modifications or derivative works of this code must retain this
# copyright notice, and modified files need to carry a notice indicating
# that they have been altered from the originals.

"""Data type handling for state vectors."""

from __future__ import annotations

import numpy as np
from numpy.typing import DTypeLike

from ffsim._gpu import is_gpu_array

_SUPPORTED_STATE_DTYPES = (np.dtype(np.complex64), np.dtype(np.complex128))


def complex_state_dtype(dtype: DTypeLike) -> np.dtype:
    """Return the complex dtype that gates use for a vector of the given dtype.

    Single-precision inputs (float16, float32, complex64) map to complex64.
    Double-precision floats, integers, and booleans map to complex128.
    Extended-precision and non-numeric dtypes are not supported.

    Raises:
        TypeError: The dtype is not supported.
    """
    dtype = np.dtype(dtype)
    if dtype.kind in "biu":
        return np.dtype(np.complex128)
    if dtype.kind in "fc":
        target = np.result_type(dtype, np.complex64)
        if target in _SUPPORTED_STATE_DTYPES:
            return target
    raise TypeError(
        f"Unsupported state vector dtype: {dtype}. "
        "Supported dtypes are complex64 and complex128. "
        "Real inputs are promoted to the complex dtype of the same precision."
    )


def as_complex_state_vector(vec: np.ndarray, *, copy: bool) -> np.ndarray:
    """Promote a state vector to a supported complex dtype.

    If ``copy`` is True, the returned array never shares memory with ``vec``.
    If ``copy`` is False, ``vec`` itself is returned when it already has a
    supported dtype.

    A CuPy array stays on the device.
    """
    if not is_gpu_array(vec):
        vec = np.asarray(vec)
    return vec.astype(complex_state_dtype(vec.dtype), copy=copy)


def as_double_precision(arr: np.ndarray, *, copy: bool = False) -> np.ndarray:
    """Cast an array to double precision, keeping it real or complex.

    Real arrays become float64 and complex arrays become complex128. Used for
    state vectors passed to PySCF FCI kernels, which only handle float64 data,
    and for Hamiltonian coefficients, orbital rotations, and other operator data,
    which are kept in double precision even when the state vector is in single
    precision.

    If ``copy`` is True, the returned array never shares memory with ``arr``.
    If ``copy`` is False, ``arr`` itself is returned when it is already in double
    precision.
    """
    arr = np.asarray(arr)
    target = np.complex128 if np.iscomplexobj(arr) else np.float64
    return arr.astype(target, copy=copy)
