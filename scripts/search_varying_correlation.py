"""Search for a counterexample to E[log det P] <= the Wishart value when the covariance matrix changes
from one observation to the next (theory/propositions.md, Proposition 6, cases that are not covered).

P = (1/m) sum_i S_i^{1/2} z_i z_i' S_i^{1/2} with the average of the S_i equal to I. Exploratory; a search
that finds nothing is not a proof. For N = m = 2 the closed form in the notes is compared with simulation."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np  # noqa: E402

from rce.theory import airm_scale  # noqa: E402

DRAWS, DESIGNS = 40000, 150


def mean_logdet(S: np.ndarray, Z: np.ndarray) -> tuple[float, float]:
    e, Q = np.linalg.eigh(S)               # S_i may be numerically singular
    V = np.einsum("mij,mj,kmj->kmi", Q, np.sqrt(np.maximum(e, 0)), Z)
    x = np.linalg.slogdet(np.einsum("kmi,kmj->kij", V, V) / S.shape[0])[1]
    return x.mean(), x.std() / len(x) ** 0.5


def design(kind: str, N: int, m: int, g: np.random.Generator) -> np.ndarray:
    if kind == "volatility only":          # constant correlation, asset volatilities move separately
        A = g.standard_normal((N, 2 * N))
        R = A @ A.T
        d = np.exp(g.choice([0.3, 1, 2]) * g.standard_normal((m, N)))
        S = R * d[:, :, None] * d[:, None, :]
    else:                                  # arbitrary matrices of random rank
        r = g.integers(1, N + 1)
        A = g.standard_normal((m, N, r)) * np.exp(g.choice([0, 1, 2]) * g.standard_normal((m, 1, r)))
        S = np.einsum("mir,mjr->mij", A, A) + 1e-9 * np.eye(N)
    L = np.linalg.inv(np.linalg.cholesky(S.mean(0)))
    return L @ S @ L.T


if __name__ == "__main__":
    g = np.random.default_rng(20261223)
    for kind in ("volatility only", "arbitrary"):
        for N, m in ((2, 3), (3, 3), (3, 6), (5, 5), (5, 8), (5, 21)):
            Z, top = g.standard_normal((DRAWS, m, N)), N * np.log(airm_scale(N, m))
            z = [(lambda a: (a[0] - top) / a[1])(mean_logdet(design(kind, N, m, g), Z)) for _ in range(DESIGNS)]
            print(f"{kind:16s} N={N} m={m}: largest z of E log det minus Wishart value {max(z):.1f}")
    Z = g.standard_normal((2_000_000, 2, 2))
    for _ in range(4):
        S = design("arbitrary", 2, 2, g)
        a, se = mean_logdet(S, Z)
        d = np.sqrt(np.maximum(np.linalg.det(S), 0))
        form = 2 * np.log(airm_scale(2, 2)) + np.log(np.linalg.det(S.sum(0)) - (d[0] - d[1]) ** 2) - 2 * np.log(2)
        print(f"N=m=2: simulated {a:.4f} +- {se:.4f}, closed form {form:.4f}")
