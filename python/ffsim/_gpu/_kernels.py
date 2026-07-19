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

"""Helpers for launching raw CUDA kernels.

Kernels that modify the state vector are templates over the real type ``T`` of
the vector entries ``complex<T>``, instantiated for ``float`` (complex64) and
``double`` (complex128). Gate parameters and intermediate phases are always
passed in double precision and rounded to ``T`` once inside the kernel, matching
the Rust kernels in ``ffsim._lib``.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import cupy  # type: ignore
import numpy as np

BLOCK_SIZE = 256

_REAL_TYPES = {np.dtype(np.complex64): "float", np.dtype(np.complex128): "double"}


def instantiations(*names: str) -> list[str]:
    """Return the name expressions of the single and double precision kernels.

    Pass the result as the ``name_expressions`` argument of ``cupy.RawModule``.
    """
    return [f"{name}<{real}>" for name in names for real in _REAL_TYPES.values()]


def instantiation(name: str, vec: cupy.ndarray) -> str:
    """Return the name expression of the kernel matching the vector's precision."""
    return f"{name}<{_REAL_TYPES[vec.dtype]}>"


@cache
def _get_function(device_id: int, module: Any, name: str) -> Any:
    """Look up a kernel, once per device.

    A ``RawModule`` compiles separately for each device, so the looked up
    function may only be launched on the device that was current when it was
    retrieved.
    """
    return module.get_function(name)


def launch(module: Any, name: str, size: int, args: tuple) -> None:
    """Launch a kernel with one thread per element.

    Args:
        module: The module containing the kernel.
        name: The name of the kernel.
        size: The number of elements to process.
        args: The kernel arguments.
    """
    if not size:
        return
    kernel = _get_function(cupy.cuda.runtime.getDevice(), module, name)
    n_blocks = (size + BLOCK_SIZE - 1) // BLOCK_SIZE
    kernel((n_blocks,), (BLOCK_SIZE,), args)
