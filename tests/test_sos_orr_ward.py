"""Tests for the Orr-Ward SOS assembly (SHINE v3.6)."""
import itertools
import numpy as np
import pytest

from shine.chi2.tensor import orr_ward_shg


def _two_level(mu=1.3, dmu=0.7, E=2.5):
    mu_ge = np.array([[mu, 0.0, 0.0]])
    mu_bar = np.zeros((3, 1, 1)); mu_bar[0, 0, 0] = dmu
    return mu_ge, mu_bar, np.array([E])


@pytest.mark.parametrize("w", [0.0, 0.3, 0.8])
def test_two_level_limit_taylor_convention(w):
    mu, dmu, E = 1.3, 0.7, 2.5
    mu_ge, mu_bar, En = _two_level(mu, dmu, E)
    b = orr_ward_shg(mu_ge, mu_bar, En, omega_eV=w, gamma_eV=0.0)
    ref = 6 * mu**2 * dmu * E**2 / ((E**2 - w**2) * (E**2 - 4 * w**2))
    assert b[0, 0, 0].real == pytest.approx(ref, rel=1e-12)
    assert np.allclose(np.delete(b.ravel(), 0), 0.0)


def _random_states(N=7, seed=3):
    rng = np.random.default_rng(seed)
    mu_ge = rng.normal(size=(N, 3))
    A = rng.normal(size=(3, N, N)); mu_bar = A + A.transpose(0, 2, 1)
    E = np.sort(rng.uniform(2.0, 6.0, size=N))
    return mu_ge, mu_bar, E


def test_static_full_is_kleinman_symmetric():
    b = orr_ward_shg(*_random_states(), omega_eV=0.0).real
    for p in itertools.permutations(range(3)):
        assert np.allclose(b, b.transpose(p))


def test_dynamic_full_symmetric_in_input_indices():
    b = orr_ward_shg(*_random_states(), omega_eV=0.9, gamma_eV=0.05)
    assert np.allclose(b, b.transpose(0, 2, 1))


def test_static_full_equals_permutation_sum_of_single_term():
    mu_ge, mu_bar, E = _random_states()
    T = np.einsum("ni,jnm,mk->ijk", mu_ge, mu_bar / (E[:, None] * E[None, :]), mu_ge)
    ref = sum(T.transpose(p) for p in itertools.permutations(range(3)))
    assert np.allclose(orr_ward_shg(mu_ge, mu_bar, E).real, ref)


def test_legacy_reproduces_pre_v36_assembly():
    mu_ge, mu_bar, E = _random_states()
    w, g = 0.4, 0.05
    D = (E[:, None] - 2 * w - 1j * g) * (E[None, :] - w - 1j * g)
    old = np.zeros((3, 3, 3), complex)
    for i, j, k in itertools.product(range(3), repeat=3):
        old[i, j, k] = np.einsum("n,nm,m->", mu_ge[:, i], mu_bar[j] / D, mu_ge[:, k])
    old = (old + old.transpose(0, 2, 1)) / 2
    assert np.allclose(orr_ward_shg(mu_ge, mu_bar, E, w, g, "legacy_single_term"), old)


def test_unknown_expression_rejected():
    with pytest.raises(ValueError):
        orr_ward_shg(*_random_states(), expression="half")
