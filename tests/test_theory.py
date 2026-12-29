"""Numerical checks of the propositions in theory/propositions.md."""
import numpy as np

from rce import spd
from rce.theory import airm_scale, airm_scale_first_order, airm_scale_mp


def _sigma(N, seed=0):
    rng = np.random.default_rng(seed)
    b = rng.uniform(0.6, 1.4, N)
    return np.outer(b, b) + np.diag(rng.uniform(0.3, 1.2, N))


def _proxies(Sigma, m, n, seed, df=None):
    """n realized second moments of m returns; Gaussian, or multivariate t with `df` (unit variance scale)."""
    rng = np.random.default_rng(seed)
    N = Sigma.shape[0]
    L = np.linalg.cholesky(Sigma)
    out = []
    for _ in range(n):
        Z = rng.normal(size=(m, N))
        if df is not None:
            Z *= np.sqrt((df - 2) / rng.chisquare(df, size=(m, 1)))
        R = Z @ L.T
        out.append(R.T @ R / m)
    return out


def test_prop1_determinant_identity_is_exact_for_any_sample():
    # Karcher (AIRM) mean and Log-Euclidean mean of ANY SPD sample have log det = mean log det
    S = _sigma(5)
    for df in (None, 5):
        Ps = _proxies(S, 12, 300, seed=1, df=df)
        mld = np.mean([np.linalg.slogdet(P)[1] for P in Ps])
        assert np.isclose(np.linalg.slogdet(spd.mean_airm(Ps))[1], mld, atol=1e-8)
        assert np.isclose(np.linalg.slogdet(spd.mean_le(Ps))[1], mld, atol=1e-10)
        assert mld < np.linalg.slogdet(spd.mean_euclid(Ps))[1]            # Jensen, strict


def test_prop2_wishart_closed_form():
    N, m = 5, 12
    S = _sigma(N)
    M = spd.mean_airm(_proxies(S, m, 20000, seed=2))
    c = airm_scale(N, m)
    assert abs(np.trace(np.linalg.solve(S, M)) / N - c) < 0.01            # M = c * Sigma
    assert np.linalg.norm(np.linalg.solve(S, M) - c * np.eye(N)) < 0.03
    assert c < 1


def test_prop2_multivariate_t_returns_give_a_smaller_scalar():
    N, m = 5, 12
    S = _sigma(N)
    M = spd.mean_airm(_proxies(S, m, 20000, seed=3, df=5))
    A = np.linalg.solve(S, M)
    c_t = np.trace(A) / N
    assert np.linalg.norm(A - c_t * np.eye(N)) < 0.04                      # still a multiple of Sigma
    assert c_t < airm_scale(N, m) - 0.03                                   # heavier tails -> more bias


def test_prop3_scaling_identity():
    rng = np.random.default_rng(4)
    A, B = rng.normal(size=(6, 6)), rng.normal(size=(6, 6))
    H, P = A @ A.T + np.eye(6), B @ B.T + 0.5 * np.eye(6)
    for s in (0.3, 0.7257, 1.9):
        rhs = 6 * np.log(s) ** 2 + 2 * np.log(s) * (np.linalg.slogdet(H)[1] - np.linalg.slogdet(P)[1])
        assert np.isclose(spd.dist_le(s * H, P) ** 2 - spd.dist_le(H, P) ** 2, rhs)
        assert np.isclose(spd.dist_airm(s * H, P) ** 2 - spd.dist_airm(H, P) ** 2, rhs)


def test_prop4_bw_barycenter_trace():
    S = _sigma(5)
    Ps = _proxies(S, 12, 400, seed=5)
    assert np.trace(spd.mean_bw(Ps)) < np.trace(spd.mean_euclid(Ps))


def test_scale_approximations():
    assert abs(np.log(airm_scale(10, 2520)) - np.log(airm_scale_first_order(10, 2520))) < 1e-4
    assert abs(np.log(airm_scale(200, 400)) - np.log(airm_scale_mp(0.5))) < 0.01
    # monotone in m (more precise proxy -> less distortion) and in N
    assert airm_scale(10, 21) < airm_scale(10, 63) < airm_scale(10, 252) < 1
    assert airm_scale(20, 63) < airm_scale(10, 63)


def test_airm_splits_into_scale_and_shape():
    from rce.calibrated import unit_det
    rng = np.random.default_rng(6)
    A, B = rng.normal(size=(5, 5)), rng.normal(size=(5, 5))
    A, B = A @ A.T + np.eye(5), B @ B.T + 0.3 * np.eye(5)
    lg = lambda X: np.linalg.slogdet(X)[1] / 5  # noqa: E731
    assert np.isclose(spd.dist_airm(A, B) ** 2, 5 * (lg(A) - lg(B)) ** 2 + spd.dist_airm(unit_det(A), unit_det(B)) ** 2)
    # the geodesic acts separately on the two parts
    G = spd.airm_geodesic(A, B, 0.3)
    assert np.isclose(lg(G), 0.7 * lg(A) + 0.3 * lg(B))
    assert np.allclose(unit_det(G), spd.airm_geodesic(unit_det(A), unit_det(B), 0.3))


def test_calibrated_path_is_causal_and_scale_free():
    from rce.calibrated import Calibrated, calibrate_path
    from rce.models import smooth_path
    rng = np.random.default_rng(8)
    Ps = np.stack(_proxies(_sigma(4), 21, 90, seed=9))
    F = smooth_path(Ps, 0.2, "AI")
    C0 = calibrate_path(F, Ps, 0.1)
    assert np.allclose(calibrate_path(3.7 * F, Ps, 0.1)[20:], C0[20:])       # level of F is irrelevant
    P2 = Ps.copy(); P2[61:] *= rng.uniform(0.2, 4.0)
    C1 = calibrate_path(smooth_path(P2, 0.2, "AI"), P2, 0.1)
    assert np.allclose(C0[:61], C1[:61], equal_nan=True)
    m0, m1 = Calibrated(Ps, "AI", win=30), Calibrated(P2, "AI", win=30)
    assert np.allclose(m0.forecast(60), m1.forecast(60))


def _mean_logdet(W, N, g):
    """Monte Carlo mean and standard error of log det(sum_i w_i z_i z_i') / N; W is draws x m."""
    Z = g.standard_normal((len(W), W.shape[1], N))
    x = np.linalg.slogdet(np.einsum("kmi,km,kmj->kij", Z, W, Z))[1] / N
    return x.mean(), x.std() / len(x) ** 0.5


def test_unequal_or_random_weights_lower_the_optimal_scale():
    """Proposition 6: c_w < c(N, m) for unequal, heavy-tailed and level-random weights; equality for 1/m."""
    from rce.theory import airm_scale
    g, K = np.random.default_rng(11), 20000
    for N, m in ((3, 5), (5, 21), (10, 16)):
        top = np.log(airm_scale(N, m))
        a, se = _mean_logdet(np.full((K, m), 1 / m), N, g)
        assert abs(a - top) < 4 * se
        u = 1 + 8 * (2 * np.linspace(0, 1, m) - 1) ** 4
        level = np.exp(0.5 * g.standard_normal((K, 1)) - 0.125)
        for W in (np.tile(u / u.sum(), (K, 1)), 3 / g.chisquare(5, (K, m)) / m, level * np.full((K, m), 1 / m)):
            a, se = _mean_logdet(W, N, g)
            assert a < top - 4 * se


def test_effective_observations_give_the_first_order_scale():
    from rce.theory import effective_obs
    g, N, m = np.random.default_rng(12), 10, 240
    assert abs(effective_obs(np.ones(7)) - 7) < 1e-12
    u = 1 + 8 * (2 * np.linspace(0, 1, m) - 1) ** 4
    a, _ = _mean_logdet(np.tile(u / u.sum(), (3000, 1)), N, g)
    assert abs(a + (N + 1) / (2 * effective_obs(u))) < 0.03 * abs(a)


def test_heavy_tails_outside_the_scale_mixture_class_can_raise_the_scale():
    """Elliptical returns with infinite kurtosis whose c is above the Wishart value (reviewer's example)."""
    from rce.theory import airm_scale
    g, K, N, m = np.random.default_rng(14), 20000, 10, 21
    U = g.standard_normal((K, m, N))
    U /= np.linalg.norm(U, axis=2, keepdims=True)
    r2 = np.where(g.random((K, m)) < 0.01, 1 + g.pareto(1.5, (K, m)), 1.0)      # E = 0.99 + 0.01 * 3
    a = np.linalg.slogdet(np.einsum("kmi,km,kmj->kij", U, r2 * N / 1.02 / m, U))[1] / N
    assert a.mean() > np.log(airm_scale(N, m)) + 10 * a.std() / K ** 0.5


def test_every_function_of_an_intrinsic_distance_ties_the_truth_with_a_lower_forecast():
    """Proposition 7: with P = a*S or b*S, S and k*S are at the same two distances from P, and k < 1."""
    from rce.spd import dist_airm, dist_bw, dist_le
    g = np.random.default_rng(13)
    for N in (1, 2, 6):
        X = g.standard_normal((N, N + 3))
        S = X @ X.T / (N + 3)
        for a in (0.05, 0.4, 0.9):
            b = 2 - a
            for d, k in ((dist_airm, a * b), (dist_le, a * b), (dist_bw, (a ** 0.5 + b ** 0.5 - 1) ** 2)):
                assert 0 < k < 1
                truth = [float(d(S, a * S)), float(d(S, b * S))]
                low = [float(d(k * S, b * S)), float(d(k * S, a * S))]
                np.testing.assert_allclose(truth, low, rtol=1e-6)
