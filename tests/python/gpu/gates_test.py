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

"""Tests for applying gates to state vectors on the GPU."""

from __future__ import annotations

import itertools

import numpy as np
import pytest
from numpy.typing import DTypeLike

import ffsim

cupy = pytest.importorskip("cupy")

try:
    _n_devices = cupy.cuda.runtime.getDeviceCount()
except Exception:
    _n_devices = 0
if not _n_devices:
    pytest.skip("No CUDA device available", allow_module_level=True)

RNG = np.random.default_rng(207565096174961528831938608099311132632)


def _assert_matches_cpu(gpu_result, cpu_result):
    assert isinstance(gpu_result, cupy.ndarray)
    assert gpu_result.dtype == cpu_result.dtype
    atol = 1e-6 if cpu_result.dtype == np.complex64 else 1e-12
    np.testing.assert_allclose(cupy.asnumpy(gpu_result), cpu_result, atol=atol)


@pytest.mark.parametrize(
    "norb, nelec", ffsim.testing.generate_norb_nelec(exhaustive=False)
)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_apply_orbital_rotation_spinful(
    norb: int, nelec: tuple[int, int], dtype: DTypeLike
):
    """Test applying an orbital rotation on the GPU, spinful."""
    dim = ffsim.dim(norb, nelec)
    vec = ffsim.random.random_state_vector(dim, seed=RNG).astype(dtype)
    vec_gpu = cupy.asarray(vec)
    mat_a = ffsim.random.random_unitary(norb, seed=RNG)
    mat_b = ffsim.random.random_unitary(norb, seed=RNG)
    mats: list[np.ndarray | tuple[np.ndarray | None, np.ndarray | None]] = [
        mat_a,
        (mat_a, mat_b),
        (mat_a, None),
        (None, mat_b),
        (None, None),
    ]
    for mat in mats:
        cpu_result = ffsim.apply_orbital_rotation(vec, mat, norb, nelec)
        gpu_result = ffsim.apply_orbital_rotation(vec_gpu, mat, norb, nelec)
        _assert_matches_cpu(gpu_result, cpu_result)
        # copy=True should leave the original vector untouched
        np.testing.assert_array_equal(cupy.asnumpy(vec_gpu), vec)


@pytest.mark.parametrize(
    "norb, nocc", ffsim.testing.generate_norb_nocc(exhaustive=False)
)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_apply_orbital_rotation_spinless(norb: int, nocc: int, dtype: DTypeLike):
    """Test applying an orbital rotation on the GPU, spinless."""
    dim = ffsim.dim(norb, nocc)
    vec = ffsim.random.random_state_vector(dim, seed=RNG).astype(dtype)
    vec_gpu = cupy.asarray(vec)
    mat = ffsim.random.random_unitary(norb, seed=RNG)
    cpu_result = ffsim.apply_orbital_rotation(vec, mat, norb, nocc)
    gpu_result = ffsim.apply_orbital_rotation(vec_gpu, mat, norb, nocc)
    _assert_matches_cpu(gpu_result, cpu_result)


@pytest.mark.parametrize(
    "norb, nelec", ffsim.testing.generate_norb_nelec(exhaustive=False)
)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_apply_num_op_sum_evolution_spinful(
    norb: int, nelec: tuple[int, int], dtype: DTypeLike
):
    """Test applying number operator sum evolution on the GPU, spinful."""
    dim = ffsim.dim(norb, nelec)
    vec = ffsim.random.random_state_vector(dim, seed=RNG).astype(dtype)
    vec_gpu = cupy.asarray(vec)
    coeffs_a = RNG.standard_normal(norb)
    coeffs_b = RNG.standard_normal(norb)
    time = RNG.standard_normal()
    orbital_rotation = ffsim.random.random_unitary(norb, seed=RNG)
    all_coeffs: list[np.ndarray | tuple[np.ndarray | None, np.ndarray | None]] = [
        coeffs_a,
        (coeffs_a, coeffs_b),
        (coeffs_a, None),
        (None, coeffs_b),
    ]
    for coeffs in all_coeffs:
        for rotation in [None, orbital_rotation]:
            cpu_result = ffsim.apply_num_op_sum_evolution(
                vec, coeffs, time, norb, nelec, orbital_rotation=rotation
            )
            gpu_result = ffsim.apply_num_op_sum_evolution(
                vec_gpu, coeffs, time, norb, nelec, orbital_rotation=rotation
            )
            _assert_matches_cpu(gpu_result, cpu_result)


@pytest.mark.parametrize(
    "norb, nocc", ffsim.testing.generate_norb_nocc(exhaustive=False)
)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_apply_num_op_sum_evolution_spinless(norb: int, nocc: int, dtype: DTypeLike):
    """Test applying number operator sum evolution on the GPU, spinless."""
    dim = ffsim.dim(norb, nocc)
    vec = ffsim.random.random_state_vector(dim, seed=RNG).astype(dtype)
    vec_gpu = cupy.asarray(vec)
    coeffs = RNG.standard_normal(norb)
    time = RNG.standard_normal()
    orbital_rotation = ffsim.random.random_unitary(norb, seed=RNG)
    for rotation in [None, orbital_rotation]:
        cpu_result = ffsim.apply_num_op_sum_evolution(
            vec, coeffs, time, norb, nocc, orbital_rotation=rotation
        )
        gpu_result = ffsim.apply_num_op_sum_evolution(
            vec_gpu, coeffs, time, norb, nocc, orbital_rotation=rotation
        )
        _assert_matches_cpu(gpu_result, cpu_result)


@pytest.mark.parametrize(
    "norb, nelec, z_representation",
    [
        (norb, nelec, z_representation)
        for (norb, nelec), z_representation in itertools.product(
            ffsim.testing.generate_norb_nelec(exhaustive=False), [False, True]
        )
    ],
)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_apply_diag_coulomb_evolution_spinful(
    norb: int, nelec: tuple[int, int], z_representation: bool, dtype: DTypeLike
):
    """Test applying diagonal Coulomb evolution on the GPU, spinful."""
    dim = ffsim.dim(norb, nelec)
    vec = ffsim.random.random_state_vector(dim, seed=RNG).astype(dtype)
    vec_gpu = cupy.asarray(vec)
    mat_aa = ffsim.random.random_real_symmetric_matrix(norb, seed=RNG)
    mat_ab = ffsim.random.random_real_symmetric_matrix(norb, seed=RNG)
    mat_bb = ffsim.random.random_real_symmetric_matrix(norb, seed=RNG)
    time = RNG.standard_normal()
    orbital_rotation = ffsim.random.random_unitary(norb, seed=RNG)
    mats: list[
        np.ndarray | tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]
    ] = [
        mat_aa,
        (mat_aa, mat_ab, mat_bb),
        (mat_aa, None, None),
        (None, mat_ab, None),
        (None, None, mat_bb),
    ]
    for mat in mats:
        for rotation in [None, orbital_rotation]:
            cpu_result = ffsim.apply_diag_coulomb_evolution(
                vec,
                mat,
                time,
                norb,
                nelec,
                orbital_rotation=rotation,
                z_representation=z_representation,
            )
            gpu_result = ffsim.apply_diag_coulomb_evolution(
                vec_gpu,
                mat,
                time,
                norb,
                nelec,
                orbital_rotation=rotation,
                z_representation=z_representation,
            )
            _assert_matches_cpu(gpu_result, cpu_result)


@pytest.mark.parametrize(
    "norb, nocc", ffsim.testing.generate_norb_nocc(exhaustive=False)
)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_apply_diag_coulomb_evolution_spinless(norb: int, nocc: int, dtype: DTypeLike):
    """Test applying diagonal Coulomb evolution on the GPU, spinless."""
    dim = ffsim.dim(norb, nocc)
    vec = ffsim.random.random_state_vector(dim, seed=RNG).astype(dtype)
    vec_gpu = cupy.asarray(vec)
    mat = ffsim.random.random_real_symmetric_matrix(norb, seed=RNG)
    time = RNG.standard_normal()
    orbital_rotation = ffsim.random.random_unitary(norb, seed=RNG)
    for rotation in [None, orbital_rotation]:
        cpu_result = ffsim.apply_diag_coulomb_evolution(
            vec, mat, time, norb, nocc, orbital_rotation=rotation
        )
        gpu_result = ffsim.apply_diag_coulomb_evolution(
            vec_gpu, mat, time, norb, nocc, orbital_rotation=rotation
        )
        _assert_matches_cpu(gpu_result, cpu_result)


@pytest.mark.parametrize("z_representation", [False, True])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_apply_diag_coulomb_evolution_fortran_order(
    z_representation: bool, dtype: DTypeLike
):
    """Test diagonal Coulomb evolution on the GPU with Fortran-ordered matrices."""
    norb, nelec = 5, (2, 3)
    dim = ffsim.dim(norb, nelec)
    vec = ffsim.random.random_state_vector(dim, seed=RNG).astype(dtype)
    # the alpha-beta matrix need not be symmetric, so a transposed layout would
    # silently give the wrong answer if it were read as row-major
    mat_aa = np.asfortranarray(
        ffsim.random.random_real_symmetric_matrix(norb, seed=RNG)
    )
    mat_ab = RNG.standard_normal((norb, norb)).T
    mat_bb = np.asfortranarray(
        ffsim.random.random_real_symmetric_matrix(norb, seed=RNG)
    )
    assert mat_ab.flags.f_contiguous and not mat_ab.flags.c_contiguous
    time = RNG.standard_normal()
    for mat in [(mat_aa, mat_ab, mat_bb), (None, mat_ab, None)]:
        cpu_result = ffsim.apply_diag_coulomb_evolution(
            vec, mat, time, norb, nelec, z_representation=z_representation
        )
        gpu_result = ffsim.apply_diag_coulomb_evolution(
            cupy.asarray(vec), mat, time, norb, nelec, z_representation=z_representation
        )
        _assert_matches_cpu(gpu_result, cpu_result)


@pytest.mark.parametrize("nelec", [3, (2, 3)])
def test_apply_num_op_sum_evolution_wrong_num_coeffs(nelec: int | tuple[int, int]):
    """Test that too few coefficients raise rather than read out of bounds."""
    norb = 5
    vec = cupy.asarray(ffsim.random.random_state_vector(ffsim.dim(norb, nelec)))
    with pytest.raises(ValueError, match="shape"):
        ffsim.apply_num_op_sum_evolution(
            vec, RNG.standard_normal(norb - 1), 1.0, norb, nelec
        )


@pytest.mark.parametrize("nelec", [3, (2, 3)])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_apply_num_op_sum_evolution_non_contiguous(
    nelec: int | tuple[int, int], dtype: DTypeLike
):
    """Test number operator sum evolution on the GPU with a strided vector."""
    norb = 5
    dim = ffsim.dim(norb, nelec)
    vec = ffsim.random.random_state_vector(dim, seed=RNG).astype(dtype)
    vec_gpu = cupy.asarray(np.repeat(vec, 2))[::2]
    assert not vec_gpu.flags.c_contiguous
    coeffs = RNG.standard_normal(norb)
    time = RNG.standard_normal()
    cpu_result = ffsim.apply_num_op_sum_evolution(vec, coeffs, time, norb, nelec)
    gpu_result = ffsim.apply_num_op_sum_evolution(
        vec_gpu, coeffs, time, norb, nelec, copy=False
    )
    _assert_matches_cpu(gpu_result, cpu_result)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_basic_gates(dtype: DTypeLike):
    """Test applying basic gates on the GPU."""
    norb = 5
    nelec = (3, 2)
    dim = ffsim.dim(norb, nelec)
    vec = ffsim.random.random_state_vector(dim, seed=RNG).astype(dtype)
    vec_gpu = cupy.asarray(vec)
    theta = RNG.standard_normal()
    phi = RNG.standard_normal()

    for target_orbs in itertools.combinations(range(norb), 2):
        for spin in ffsim.Spin:
            cpu_result = ffsim.apply_givens_rotation(
                vec, theta, target_orbs, norb, nelec, spin, phi=phi
            )
            gpu_result = ffsim.apply_givens_rotation(
                vec_gpu, theta, target_orbs, norb, nelec, spin, phi=phi
            )
            _assert_matches_cpu(gpu_result, cpu_result)

            cpu_result = ffsim.apply_tunneling_interaction(
                vec, theta, target_orbs, norb, nelec, spin
            )
            gpu_result = ffsim.apply_tunneling_interaction(
                vec_gpu, theta, target_orbs, norb, nelec, spin
            )
            _assert_matches_cpu(gpu_result, cpu_result)

            cpu_result = ffsim.apply_num_num_interaction(
                vec, theta, target_orbs, norb, nelec, spin
            )
            gpu_result = ffsim.apply_num_num_interaction(
                vec_gpu, theta, target_orbs, norb, nelec, spin
            )
            _assert_matches_cpu(gpu_result, cpu_result)

            cpu_result = ffsim.apply_hop_gate(
                vec, theta, target_orbs, norb, nelec, spin
            )
            gpu_result = ffsim.apply_hop_gate(
                vec_gpu, theta, target_orbs, norb, nelec, spin
            )
            _assert_matches_cpu(gpu_result, cpu_result)

            cpu_result = ffsim.apply_fsim_gate(
                vec, theta, phi, target_orbs, norb, nelec, spin
            )
            gpu_result = ffsim.apply_fsim_gate(
                vec_gpu, theta, phi, target_orbs, norb, nelec, spin
            )
            _assert_matches_cpu(gpu_result, cpu_result)

    for target_orb in range(norb):
        for spin in ffsim.Spin:
            cpu_result = ffsim.apply_num_interaction(
                vec, theta, target_orb, norb, nelec, spin
            )
            gpu_result = ffsim.apply_num_interaction(
                vec_gpu, theta, target_orb, norb, nelec, spin
            )
            _assert_matches_cpu(gpu_result, cpu_result)

        cpu_result = ffsim.apply_on_site_interaction(
            vec, theta, target_orb, norb, nelec
        )
        gpu_result = ffsim.apply_on_site_interaction(
            vec_gpu, theta, target_orb, norb, nelec
        )
        _assert_matches_cpu(gpu_result, cpu_result)


@pytest.mark.parametrize(
    "norb, nelec", ffsim.testing.generate_norb_nelec(exhaustive=False)
)
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_apply_num_op_prod_random_state(
    norb: int, nelec: tuple[int, int], dtype: DTypeLike
):
    """Test number operator product interaction on the GPU on a random state."""
    dim = ffsim.dim(norb, nelec)
    vec = ffsim.random.random_state_vector(dim, seed=RNG).astype(dtype)
    vec_gpu = cupy.asarray(vec)
    theta = RNG.uniform(-10, 10)
    # Target sets may be empty on either side, and may contain more orbitals
    # than there are electrons of that spin
    for n_a, n_b in itertools.product(range(min(norb, 3) + 1), repeat=2):
        alpha_orbs = list(RNG.choice(norb, size=n_a, replace=False))
        beta_orbs = list(RNG.choice(norb, size=n_b, replace=False))
        cpu_result = ffsim.apply_num_op_prod_interaction(
            vec, theta, target_orbs=(alpha_orbs, beta_orbs), norb=norb, nelec=nelec
        )
        gpu_result = ffsim.apply_num_op_prod_interaction(
            vec_gpu, theta, target_orbs=(alpha_orbs, beta_orbs), norb=norb, nelec=nelec
        )
        _assert_matches_cpu(gpu_result, cpu_result)
        np.testing.assert_array_equal(cupy.asnumpy(vec_gpu), vec)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_apply_num_op_prod_strided_in_place(dtype: DTypeLike):
    """Test number operator product interaction in-place on a strided GPU vector."""
    norb = 4
    nelec = (2, 2)
    dim = ffsim.dim(norb, nelec)
    buf = cupy.asarray(
        ffsim.random.random_state_vector(2 * dim, seed=RNG).astype(dtype)
    )
    # The reshaped view of a strided vector is not C-contiguous
    vec = buf[::2]
    theta = RNG.uniform(-10, 10)
    target_orbs = ([0], [1])
    expected = ffsim.apply_num_op_prod_interaction(
        cupy.asnumpy(vec), theta, target_orbs=target_orbs, norb=norb, nelec=nelec
    )
    result = ffsim.apply_num_op_prod_interaction(
        vec, theta, target_orbs=target_orbs, norb=norb, nelec=nelec, copy=False
    )
    _assert_matches_cpu(result, expected)
    _assert_matches_cpu(vec, expected)


@pytest.mark.parametrize("shape", [(1000, 400), (100_000, 1), (1, 100_000), (7, 5)])
@pytest.mark.parametrize("layout", ["C", "F", "strided", "reversed"])
@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_apply_phase_shift_in_place(
    shape: tuple[int, int], layout: str, dtype: DTypeLike
):
    """Test the GPU phase shift kernel on a submatrix."""
    from ffsim._gpu.gates.phase_shift import apply_phase_shift_in_place

    n_rows, n_cols = shape
    for row_sel, col_sel in itertools.product([None, "subset", "empty"], repeat=2):
        if layout == "strided":
            base = cupy.asarray(
                (RNG.standard_normal((n_rows, 2 * n_cols)) + 0j).astype(dtype)
            )
            mat = base[:, ::2]
        elif layout == "reversed":
            mat = cupy.asarray(
                (RNG.standard_normal((n_rows, n_cols)) + 0j).astype(dtype)
            )[::-1, ::-1]
        else:
            mat = cupy.asarray(
                (RNG.standard_normal((n_rows, n_cols)) + 0j).astype(dtype)
            )
            if layout == "F":
                mat = cupy.asfortranarray(mat)
        row_indices = _random_indices(n_rows, row_sel)
        col_indices = _random_indices(n_cols, col_sel)
        phase = np.exp(1j * RNG.uniform(-np.pi, np.pi))
        expected = cupy.asnumpy(mat)
        rows = slice(None) if row_indices is None else row_indices
        cols = slice(None) if col_indices is None else col_indices
        if row_indices is not None and col_indices is not None:
            expected[np.ix_(row_indices, col_indices)] *= phase
        else:
            expected[rows, cols] *= phase
        apply_phase_shift_in_place(
            mat,
            phase,
            None if row_indices is None else cupy.asarray(row_indices),
            None if col_indices is None else cupy.asarray(col_indices),
        )
        assert mat.dtype == dtype
        rtol = 1e-6 if dtype == np.complex64 else 1e-7
        np.testing.assert_allclose(cupy.asnumpy(mat), expected, rtol=rtol)


def _random_indices(n: int, selection: str | None) -> np.ndarray | None:
    if selection is None:
        return None
    if selection == "empty":
        return np.array([], dtype=np.uint64)
    return RNG.choice(n, size=max(1, n // 2), replace=False).astype(np.uint64)


@pytest.mark.parametrize(
    "dtype, expected_dtype",
    [
        (np.float32, np.complex64),
        (np.float64, np.complex128),
        (np.complex64, np.complex64),
        (np.complex128, np.complex128),
    ],
)
def test_state_vector_dtype(dtype: DTypeLike, expected_dtype: DTypeLike):
    """Test that GPU gates keep complex dtypes and promote real ones."""
    norb = 5
    nelec = (3, 2)
    dim = ffsim.dim(norb, nelec)
    vec = ffsim.random.random_state_vector(dim, seed=RNG)
    vec = (vec.real if np.dtype(dtype).kind == "f" else vec).astype(dtype)
    vec_gpu = cupy.asarray(vec)
    mat = ffsim.random.random_unitary(norb, seed=RNG)
    diag_coulomb_mat = ffsim.random.random_real_symmetric_matrix(norb, seed=RNG)
    coeffs = RNG.standard_normal(norb)
    for gate in [
        lambda v: ffsim.apply_orbital_rotation(v, mat, norb, nelec),
        lambda v: ffsim.apply_num_op_sum_evolution(v, coeffs, 0.5, norb, nelec),
        lambda v: ffsim.apply_diag_coulomb_evolution(
            v, diag_coulomb_mat, 0.5, norb, nelec
        ),
        lambda v: ffsim.apply_num_num_interaction(v, 0.5, (0, 2), norb, nelec),
    ]:
        gpu_result = gate(vec_gpu)
        cpu_result = gate(vec)
        assert gpu_result.dtype == expected_dtype
        _assert_matches_cpu(gpu_result, cpu_result)
        # the input is left untouched, even when it is promoted
        assert vec_gpu.dtype == dtype
        np.testing.assert_array_equal(cupy.asnumpy(vec_gpu), vec)


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
def test_in_place(dtype: DTypeLike):
    """Test that copy=False operates in place on a complex GPU vector."""
    norb = 5
    nelec = (3, 2)
    dim = ffsim.dim(norb, nelec)
    vec = ffsim.random.random_state_vector(dim, seed=RNG).astype(dtype)
    vec_gpu = cupy.asarray(vec)
    coeffs = RNG.standard_normal(norb)
    expected = ffsim.apply_num_op_sum_evolution(vec, coeffs, 0.5, norb, nelec)
    result = ffsim.apply_num_op_sum_evolution(
        vec_gpu, coeffs, 0.5, norb, nelec, copy=False
    )
    assert cupy.shares_memory(result, vec_gpu)
    _assert_matches_cpu(vec_gpu, expected)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_kernel_rejects_unsupported_dtype(dtype: DTypeLike):
    """Test that the kernels reject vectors they would index incorrectly."""
    from ffsim._gpu.gates.phase_shift import apply_phase_shift_in_place

    mat = cupy.ones((3, 4), dtype=dtype)
    with pytest.raises(TypeError, match="complex64 or complex128"):
        apply_phase_shift_in_place(mat, 1j)
