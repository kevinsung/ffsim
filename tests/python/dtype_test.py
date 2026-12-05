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

"""Tests for state vector data type handling."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial

import numpy as np
import pytest
from numpy.typing import DTypeLike

import ffsim

RNG = np.random.default_rng(223104777685777786317612746867353875493)

# (input dtype, expected output dtype)
STATE_DTYPES = [
    (np.complex128, np.complex128),
    (np.complex64, np.complex64),
    (np.float64, np.complex128),
    (np.float32, np.complex64),
]


def assert_preserves_dtype(
    func: Callable[[np.ndarray, bool], np.ndarray],
    dim: int,
    in_dtype: DTypeLike,
    out_dtype: DTypeLike,
):
    """Check how func(vec, copy) handles the data type of vec.

    Complex dtypes should be preserved, real dtypes promoted to the complex dtype of
    the same precision, and the result should match double precision.
    """
    atol = 1e-5 if out_dtype == np.complex64 else 1e-12
    vec = ffsim.random.random_state_vector(dim, seed=RNG, dtype=in_dtype)
    original = vec.copy()
    expected = func(vec.astype(np.complex128), True)

    result = func(vec, True)
    assert result.dtype == out_dtype
    assert not np.shares_memory(result, vec)
    np.testing.assert_array_equal(vec, original)
    np.testing.assert_allclose(result, expected, rtol=0, atol=atol)

    result = func(vec, False)
    assert result.dtype == out_dtype
    np.testing.assert_allclose(result, expected, rtol=0, atol=atol)


@pytest.mark.parametrize("in_dtype, out_dtype", STATE_DTYPES)
@pytest.mark.parametrize(
    "gate_name",
    [
        "orbital_rotation",
        "orbital_rotation_asymmetric",
        "orbital_rotation_single_parameters",
        "num_op_sum_rotated",
        "num_op_sum_single_parameters",
        "diag_coulomb_rotated",
        "diag_coulomb_z",
        "diag_coulomb_single_parameters",
        "diag_coulomb_asymmetric",
        "quad_ham",
        "givens_rotation",
        "tunneling_interaction",
        "num_interaction",
        "num_num_interaction",
        "on_site_interaction",
        "num_op_prod_interaction",
        "hop_gate",
        "fsim_gate",
        "fswap_gate",
    ],
)
def test_gates_spinful_dtype(gate_name, in_dtype, out_dtype):
    """Spinful gates preserve complex dtypes and promote real dtypes."""
    norb, nelec = 5, (3, 2)
    dim = ffsim.dim(norb, nelec)
    mat = ffsim.random.random_unitary(norb, seed=RNG)
    mat_b = ffsim.random.random_unitary(norb, seed=RNG)
    dc_mat = ffsim.random.random_real_symmetric_matrix(norb, seed=RNG)
    coeffs = RNG.standard_normal(norb)
    quad_mat = ffsim.random.random_hermitian(norb, seed=RNG)
    gates = {
        "orbital_rotation": lambda v, copy: ffsim.apply_orbital_rotation(
            v, mat, norb, nelec, copy=copy
        ),
        "orbital_rotation_asymmetric": lambda v, copy: ffsim.apply_orbital_rotation(
            v, (mat, mat_b), norb, nelec, copy=copy
        ),
        "orbital_rotation_single_parameters": lambda v, copy: (
            ffsim.apply_orbital_rotation(
                v, mat.astype(np.complex64), norb, nelec, copy=copy
            )
        ),
        "num_op_sum_rotated": lambda v, copy: ffsim.apply_num_op_sum_evolution(
            v, coeffs, 0.7, norb, nelec, orbital_rotation=mat, copy=copy
        ),
        "num_op_sum_single_parameters": lambda v, copy: (
            ffsim.apply_num_op_sum_evolution(
                v, coeffs.astype(np.float32), 0.7, norb, nelec, copy=copy
            )
        ),
        "diag_coulomb_rotated": lambda v, copy: ffsim.apply_diag_coulomb_evolution(
            v, dc_mat, 0.7, norb, nelec, orbital_rotation=mat, copy=copy
        ),
        "diag_coulomb_z": lambda v, copy: ffsim.apply_diag_coulomb_evolution(
            v, dc_mat, 0.7, norb, nelec, z_representation=True, copy=copy
        ),
        "diag_coulomb_single_parameters": lambda v, copy: (
            ffsim.apply_diag_coulomb_evolution(
                v, dc_mat.astype(np.float32), 0.7, norb, nelec, copy=copy
            )
        ),
        "diag_coulomb_asymmetric": lambda v, copy: ffsim.apply_diag_coulomb_evolution(
            v, (dc_mat, None, dc_mat), 0.7, norb, nelec, copy=copy
        ),
        "quad_ham": lambda v, copy: ffsim.apply_quad_ham_evolution(
            v, quad_mat, 0.7, norb, nelec, copy=copy
        ),
        "givens_rotation": lambda v, copy: ffsim.apply_givens_rotation(
            v, 0.7, (1, 2), norb, nelec, phi=0.3, copy=copy
        ),
        "tunneling_interaction": lambda v, copy: ffsim.apply_tunneling_interaction(
            v, 0.7, (1, 2), norb, nelec, copy=copy
        ),
        "num_interaction": lambda v, copy: ffsim.apply_num_interaction(
            v, 0.7, 1, norb, nelec, copy=copy
        ),
        "num_num_interaction": lambda v, copy: ffsim.apply_num_num_interaction(
            v, 0.7, (1, 2), norb, nelec, copy=copy
        ),
        "on_site_interaction": lambda v, copy: ffsim.apply_on_site_interaction(
            v, 0.7, 1, norb, nelec, copy=copy
        ),
        "num_op_prod_interaction": lambda v, copy: ffsim.apply_num_op_prod_interaction(
            v, 0.7, ([1, 2], [0]), norb, nelec, copy=copy
        ),
        "hop_gate": lambda v, copy: ffsim.apply_hop_gate(
            v, 0.7, (1, 2), norb, nelec, copy=copy
        ),
        "fsim_gate": lambda v, copy: ffsim.apply_fsim_gate(
            v, 0.7, 0.3, (1, 2), norb, nelec, copy=copy
        ),
        "fswap_gate": lambda v, copy: ffsim.apply_fswap_gate(
            v, (1, 2), norb, nelec, copy=copy
        ),
    }
    assert_preserves_dtype(gates[gate_name], dim, in_dtype, out_dtype)


@pytest.mark.parametrize("in_dtype, out_dtype", STATE_DTYPES)
@pytest.mark.parametrize(
    "gate_name",
    [
        "orbital_rotation",
        "num_op_sum_rotated",
        "diag_coulomb_rotated",
        "givens_rotation",
        "num_num_interaction",
    ],
)
def test_gates_spinless_dtype(gate_name, in_dtype, out_dtype):
    """Spinless gates preserve complex dtypes and promote real dtypes."""
    norb, nelec = 5, 2
    dim = ffsim.dim(norb, nelec)
    mat = ffsim.random.random_unitary(norb, seed=RNG)
    dc_mat = ffsim.random.random_real_symmetric_matrix(norb, seed=RNG)
    coeffs = RNG.standard_normal(norb)
    gates = {
        "orbital_rotation": lambda v, copy: ffsim.apply_orbital_rotation(
            v, mat, norb, nelec, copy=copy
        ),
        "num_op_sum_rotated": lambda v, copy: ffsim.apply_num_op_sum_evolution(
            v, coeffs, 0.7, norb, nelec, orbital_rotation=mat, copy=copy
        ),
        "diag_coulomb_rotated": lambda v, copy: ffsim.apply_diag_coulomb_evolution(
            v, dc_mat, 0.7, norb, nelec, orbital_rotation=mat, copy=copy
        ),
        "givens_rotation": lambda v, copy: ffsim.apply_givens_rotation(
            v, 0.7, (1, 2), norb, nelec, copy=copy
        ),
        "num_num_interaction": lambda v, copy: ffsim.apply_num_num_interaction(
            v, 0.7, (1, 2), norb, nelec, copy=copy
        ),
    }
    assert_preserves_dtype(gates[gate_name], dim, in_dtype, out_dtype)


@pytest.mark.parametrize("in_dtype, out_dtype", STATE_DTYPES)
@pytest.mark.parametrize(
    "random_op, nelec",
    [
        pytest.param(
            partial(
                ffsim.random.random_ucj_op_spin_balanced,
                n_reps=2,
                with_final_orbital_rotation=True,
            ),
            (3, 2),
            id="ucj_spin_balanced",
        ),
        pytest.param(
            partial(
                ffsim.random.random_ucj_op_spin_unbalanced,
                n_reps=2,
                with_final_orbital_rotation=True,
            ),
            (3, 2),
            id="ucj_spin_unbalanced",
        ),
        pytest.param(
            partial(
                ffsim.random.random_ucj_op_spinless,
                n_reps=2,
                with_final_orbital_rotation=True,
            ),
            2,
            id="ucj_spinless",
        ),
        pytest.param(ffsim.random.random_givens_ansatz_op, (3, 2), id="givens_spinful"),
        pytest.param(ffsim.random.random_givens_ansatz_op, 2, id="givens_spinless"),
        pytest.param(
            ffsim.random.random_num_num_ansatz_op_spin_balanced, (3, 2), id="num_num"
        ),
        pytest.param(
            partial(
                ffsim.random.random_uccsd_op_restricted,
                nocc=2,
                with_final_orbital_rotation=True,
            ),
            (2, 2),
            id="uccsd_restricted",
        ),
        pytest.param(
            partial(
                ffsim.random.random_uccsd_op_restricted_real,
                nocc=2,
                with_final_orbital_rotation=True,
            ),
            (2, 2),
            id="uccsd_restricted_real",
        ),
        pytest.param(
            partial(
                ffsim.random.random_uccsd_op_unrestricted,
                nelec=(3, 2),
                with_final_orbital_rotation=True,
            ),
            (3, 2),
            id="uccsd_unrestricted",
        ),
        pytest.param(
            partial(
                ffsim.random.random_uccsd_op_unrestricted_real,
                nelec=(3, 2),
                with_final_orbital_rotation=True,
            ),
            (3, 2),
            id="uccsd_unrestricted_real",
        ),
        pytest.param(
            partial(
                ffsim.random.random_uccsd_op_spinless,
                nocc=2,
                with_final_orbital_rotation=True,
            ),
            2,
            id="uccsd_spinless",
        ),
        pytest.param(
            partial(
                ffsim.random.random_uccsd_op_spinless_real,
                nocc=2,
                with_final_orbital_rotation=True,
            ),
            2,
            id="uccsd_spinless_real",
        ),
    ],
)
def test_apply_unitary_dtype(random_op, nelec, in_dtype, out_dtype):
    """apply_unitary preserves complex dtypes and promotes real dtypes."""
    norb = 5
    op = random_op(norb, seed=RNG)
    assert_preserves_dtype(
        lambda v, copy: ffsim.apply_unitary(v, op, norb, nelec, copy=copy),
        ffsim.dim(norb, nelec),
        in_dtype,
        out_dtype,
    )


@pytest.mark.parametrize("in_dtype, out_dtype", STATE_DTYPES)
@pytest.mark.parametrize(
    "random_hamiltonian, simulate",
    [
        pytest.param(
            ffsim.random.random_double_factorized_hamiltonian,
            ffsim.simulate_trotter_double_factorized,
            id="double_factorized",
        ),
        pytest.param(
            ffsim.random.random_diagonal_coulomb_hamiltonian,
            ffsim.simulate_trotter_diag_coulomb_split_op,
            id="diag_coulomb",
        ),
    ],
)
def test_trotter_dtype(random_hamiltonian, simulate, in_dtype, out_dtype):
    """Trotter simulation preserves complex dtypes and promotes real dtypes."""
    norb, nelec = 5, (3, 2)
    dim = ffsim.dim(norb, nelec)
    ham = random_hamiltonian(norb, seed=RNG)
    assert_preserves_dtype(
        lambda v, copy: simulate(
            v, ham, 0.5, norb=norb, nelec=nelec, n_steps=2, order=1, copy=copy
        ),
        dim,
        in_dtype,
        out_dtype,
    )


@pytest.mark.parametrize("in_dtype, out_dtype", STATE_DTYPES)
def test_qdrift_dtype(in_dtype, out_dtype):
    """qDRIFT preserves state precision along identical sampled trajectories."""
    norb, nelec = 5, (3, 2)
    ham = ffsim.random.random_double_factorized_hamiltonian(norb, seed=RNG)
    vec = ffsim.random.random_state_vector(
        ffsim.dim(norb, nelec), seed=RNG, dtype=in_dtype
    )
    original = vec.copy()
    rng_state = RNG.bit_generator.state
    result = ffsim.simulate_qdrift_double_factorized(
        vec, ham, 0.5, norb=norb, nelec=nelec, n_steps=3, n_samples=2, seed=RNG
    )
    RNG.bit_generator.state = rng_state
    expected = ffsim.simulate_qdrift_double_factorized(
        vec.astype(np.complex128),
        ham,
        0.5,
        norb=norb,
        nelec=nelec,
        n_steps=3,
        n_samples=2,
        seed=RNG,
    )
    assert result.dtype == out_dtype
    np.testing.assert_array_equal(vec, original)
    atol = 1e-5 if out_dtype == np.complex64 else 1e-12
    np.testing.assert_allclose(result, expected, rtol=0, atol=atol)


@pytest.mark.parametrize("in_dtype, out_dtype", STATE_DTYPES)
@pytest.mark.parametrize(
    "time, n_steps, n_samples", [(0.0, 3, 1), (0.5, 0, 1), (0.0, 3, 2)]
)
def test_qdrift_no_evolution_dtype(time, n_steps, n_samples, in_dtype, out_dtype):
    """No evolution returns an independent state with the appropriate dtype."""
    norb, nelec = 5, (3, 2)
    ham = ffsim.random.random_double_factorized_hamiltonian(norb, seed=RNG)
    vec = ffsim.random.random_state_vector(
        ffsim.dim(norb, nelec), seed=RNG, dtype=in_dtype
    )
    result = ffsim.simulate_qdrift_double_factorized(
        vec,
        ham,
        time,
        norb=norb,
        nelec=nelec,
        n_steps=n_steps,
        n_samples=n_samples,
        seed=RNG,
    )
    assert result.dtype == out_dtype
    assert not np.shares_memory(result, vec)
    np.testing.assert_array_equal(result, np.broadcast_to(vec, result.shape))


@pytest.mark.parametrize(
    "dtype, double_dtype", [(np.complex64, np.complex128), (np.float32, np.float64)]
)
@pytest.mark.parametrize(
    "linop_name",
    [
        "molecular",
        "molecular_real",
        "molecular_unrestricted",
        "diag_coulomb",
        "double_factorized",
        "single_factorized",
        "fermion_operator",
        "one_body",
        "diag_coulomb_rotated",
        "num_op_sum_rotated",
    ],
)
def test_linear_operator_single_precision(linop_name, dtype, double_dtype):
    """Linear operators compute in double precision for single-precision input."""
    norb, nelec = 5, (3, 2)
    dim = ffsim.dim(norb, nelec)
    mat = ffsim.random.random_unitary(norb, seed=RNG)
    linops = {
        "molecular": lambda: ffsim.linear_operator(
            ffsim.random.random_molecular_hamiltonian(norb, seed=RNG), norb, nelec
        ),
        "molecular_real": lambda: ffsim.linear_operator(
            ffsim.random.random_molecular_hamiltonian(norb, seed=RNG, dtype=float),
            norb,
            nelec,
        ),
        "molecular_unrestricted": lambda: ffsim.linear_operator(
            ffsim.random.random_molecular_hamiltonian_unrestricted(
                norb, seed=RNG, dtype=float
            ),
            norb,
            nelec,
        ),
        "diag_coulomb": lambda: ffsim.linear_operator(
            ffsim.random.random_diagonal_coulomb_hamiltonian(norb, seed=RNG),
            norb,
            nelec,
        ),
        "double_factorized": lambda: ffsim.linear_operator(
            ffsim.random.random_double_factorized_hamiltonian(norb, seed=RNG),
            norb,
            nelec,
        ),
        "single_factorized": lambda: ffsim.linear_operator(
            ffsim.random.random_single_factorized_hamiltonian(norb, seed=RNG),
            norb,
            nelec,
        ),
        "fermion_operator": lambda: ffsim.linear_operator(
            ffsim.fermion_operator(
                ffsim.random.random_molecular_hamiltonian(norb, seed=RNG)
            ),
            norb,
            nelec,
        ),
        "one_body": lambda: ffsim.contract.one_body_linop(
            ffsim.random.random_hermitian(norb, seed=RNG), norb, nelec
        ),
        "diag_coulomb_rotated": lambda: ffsim.contract.diag_coulomb_linop(
            ffsim.random.random_real_symmetric_matrix(norb, seed=RNG),
            norb,
            nelec,
            orbital_rotation=mat,
        ),
        "num_op_sum_rotated": lambda: ffsim.contract.num_op_sum_linop(
            RNG.standard_normal(norb), norb, nelec, orbital_rotation=mat
        ),
    }
    linop = linops[linop_name]()
    vec = ffsim.random.random_state_vector(dim, seed=RNG, dtype=dtype)
    double_vec: np.ndarray = vec.astype(double_dtype)
    original = vec.copy()
    double_original = double_vec.copy()
    result = linop @ vec
    expected = linop @ double_vec
    assert result.dtype == expected.dtype
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(vec, original)
    np.testing.assert_array_equal(double_vec, double_original)
