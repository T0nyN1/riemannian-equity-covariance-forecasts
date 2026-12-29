import numpy as np
import pytest

from rce import spd


def rand_spd(n, rng, cond=50.0):
    Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
    lam = np.exp(rng.uniform(0, np.log(cond), n))
    return (Q * lam) @ Q.T


@pytest.fixture
def mats():
    rng = np.random.default_rng(0)
    return [rand_spd(6, rng) for _ in range(5)]


def test_log_exp_roundtrip(mats):
    A = mats[0]
    assert np.allclose(spd.expm(spd.logm(A)), A)
    assert np.allclose(spd.sqrtm(A) @ spd.sqrtm(A), A)
    assert np.allclose(spd.invsqrtm(A) @ A @ spd.invsqrtm(A), np.eye(6), atol=1e-10)


def test_distances_are_metrics(mats):
    A, B, C = mats[:3]
    for name, d in spd.DISTANCES.items():
        assert d(A, A) == pytest.approx(0.0, abs=1e-6), name
        assert d(A, B) == pytest.approx(d(B, A), rel=1e-8), name
        assert d(A, C) <= d(A, B) + d(B, C) + 1e-9, name


def test_airm_affine_invariance(mats):
    A, B = mats[:2]
    G = np.random.default_rng(1).standard_normal((6, 6))
    assert spd.dist_airm(G @ A @ G.T, G @ B @ G.T) == pytest.approx(spd.dist_airm(A, B), rel=1e-8)


def test_commuting_case_le_equals_airm():
    A, B = np.diag([1.0, 2.0, 5.0]), np.diag([3.0, 0.5, 5.0])
    assert spd.dist_le(A, B) == pytest.approx(spd.dist_airm(A, B))
    # BW for commuting matrices = ||A^1/2 - B^1/2||_F
    assert spd.dist_bw(A, B) == pytest.approx(np.linalg.norm(np.sqrt(A) - np.sqrt(B)))


def test_geodesics(mats):
    A, B = mats[:2]
    for geo, d in ((spd.airm_geodesic, spd.dist_airm), (spd.le_geodesic, spd.dist_le)):
        assert np.allclose(geo(A, B, 0.0), A) and np.allclose(geo(A, B, 1.0), B)
        M = geo(A, B, 0.5)
        assert d(A, M) == pytest.approx(d(A, B) / 2, rel=1e-6)
        assert spd.is_spd(geo(A, B, 2.0))  # extrapolation stays SPD
    assert np.allclose(spd.airm_exp(A, spd.airm_log(A, B)), B)


def test_means(mats):
    for name, m in spd.MEANS.items():
        assert np.allclose(m([mats[0]] * 3), mats[0], atol=1e-8), name
        M = m(mats)
        assert spd.is_spd(M), name
    # two-point AIRM mean = geodesic midpoint
    assert np.allclose(spd.mean_airm(mats[:2]), spd.airm_geodesic(mats[0], mats[1], 0.5), atol=1e-8)
    # determinant ordering (no swelling): det(geometric) <= det(arithmetic)
    assert np.linalg.det(spd.mean_le(mats)) <= np.linalg.det(spd.mean_euclid(mats))


def test_nearest_pd():
    A = np.array([[1.0, 2.0], [2.0, 1.0]])  # eigenvalues 3, -1
    P = spd.nearest_pd(A)
    assert spd.is_spd(P)
    assert np.allclose(np.linalg.eigvalsh(P)[1], 3.0)


def test_bw_geodesic(mats):
    A, B = mats[:2]
    assert np.allclose(spd.bw_geodesic(A, B, 0.0), A)
    assert np.allclose(spd.bw_geodesic(A, B, 1.0), B, atol=1e-8)
    M = spd.bw_geodesic(A, B, 0.5)
    assert spd.dist_bw(A, M) == pytest.approx(spd.dist_bw(A, B) / 2, rel=1e-6)
    assert spd.dist_bw(M, B) == pytest.approx(spd.dist_bw(A, B) / 2, rel=1e-6)
