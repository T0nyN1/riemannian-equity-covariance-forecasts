"""A-share universes for gate CN-1 (notes/preregistration_cn1.md).

Time unit: non-overlapping blocks of 21 trading days anchored at the last panel day.
Block b covers daily rows  start + 21 b .. start + 21 b + 20 ; its formation day is the row
just before it. Everything decided at a formation day uses rows up to that day only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .cn_data import CN_SRC, CNPanel

BLOCK = 21
RET_START = "1997-01-01"
GRID_START = "1997-01-14"      # first day of block 0 on the CN-1 grid
AGE = 250
MIN_FRAC = 0.90
MIN_AMOUNT = 1e6
LIQ_WIN = 63
N_ASSETS = 10

SECTORS = ("consumer", "chemicals", "pharma", "materials", "machinery", "auto_elec",
           "elec_it", "util_trans", "real_estate", "fin_comm_serv")


def sector_of(label) -> str | None:
    """Map a CSRC industry label such as 'C27医药制造业' to one of SECTORS (None if unlabeled)."""
    if not isinstance(label, str) or len(label) < 3 or not label[0].isalpha() or not label[1:3].isdigit():
        return None
    L, n = label[0], int(label[1:3])
    if L == "A" or (L == "C" and 13 <= n <= 24):
        return "consumer"
    if L == "C" and n in (25, 26, 28, 29):
        return "chemicals"
    if (L == "C" and n == 27) or L == "Q":
        return "pharma"
    if L == "B" or (L == "C" and 30 <= n <= 33):
        return "materials"
    if L == "C" and n in (34, 35, 40, 41, 42, 43):
        return "machinery"
    if L == "C" and n in (36, 37, 38):
        return "auto_elec"
    if (L == "C" and n == 39) or L == "I":
        return "elec_it"
    if L in "DEG":
        return "util_trans"
    if L == "K":
        return "real_estate"
    return "fin_comm_serv"


def load_sectors(codes) -> np.ndarray:
    ind = pd.read_csv(CN_SRC.parent / "stock_industry_with_delisted.csv", encoding="utf-8-sig")
    lab = ind.set_index("code")["industry"].map(sector_of)
    return lab.reindex(codes).to_numpy(dtype=object)


@dataclass
class Universe:
    dates: pd.DatetimeIndex     # all panel days
    codes: np.ndarray
    start: int                  # first daily row of block 0
    n_blocks: int
    elig: np.ndarray            # (days, codes) bool, causal
    liq: np.ndarray             # (days, codes) 63-day median amount on traded days, causal
    traded: np.ndarray          # (days, codes) bool
    R0: np.ndarray              # (days, codes) returns with NaN -> 0

    def rows(self, b: int) -> slice:
        return slice(self.start + BLOCK * b, self.start + BLOCK * (b + 1))

    def formation_row(self, b: int) -> int:
        return self.start + BLOCK * b - 1

    def block_traded(self) -> np.ndarray:
        """(blocks, codes) number of traded days in each block."""
        return np.stack([self.traded[self.rows(b)].sum(axis=0) for b in range(self.n_blocks)])


def build_universe(P: CNPanel, grid_start: str | None = None) -> Universe:
    """Default: blocks anchored at the last panel day (CN-1). With `grid_start`, block 0 starts
    on that date and trailing days that do not fill a block are dropped (holdout run)."""
    dates = P.returns.index
    traded = P.returns.notna()
    seen = P.listed.cumsum() > 0
    age = seen.rolling(AGE, min_periods=AGE).sum() == AGE
    frac = traded.rolling(AGE, min_periods=AGE).mean() >= MIN_FRAC
    liq = P.amount.where(traded).rolling(LIQ_WIN, min_periods=40).median()
    elig = traded & ~P.st & age & frac & (liq >= MIN_AMOUNT)
    if grid_start is None:
        i0 = dates.searchsorted(pd.Timestamp(RET_START))
        D = (len(dates) - i0) // BLOCK * BLOCK
        start = len(dates) - D
    else:
        start = dates.get_loc(pd.Timestamp(grid_start))
        D = (len(dates) - start) // BLOCK * BLOCK
    return Universe(dates, P.returns.columns.to_numpy(), start, D // BLOCK,
                    elig.to_numpy(), liq.to_numpy(), traded.to_numpy(), P.returns.fillna(0.0).to_numpy())


def _members_industry(U: Universe, sectors: np.ndarray, b: int) -> list[np.ndarray]:
    e = U.elig[U.formation_row(b)]
    return [np.flatnonzero(e & (sectors == s)) for s in SECTORS]


def _members_liquidity(U: Universe, b: int) -> list[np.ndarray]:
    f = U.formation_row(b)
    idx = np.flatnonzero(U.elig[f])
    order = idx[np.argsort(U.liq[f, idx], kind="stable")]
    return list(np.array_split(order, N_ASSETS))


def portfolio_returns(U: Universe, kind: str, sectors: np.ndarray | None = None) -> pd.DataFrame:
    """Daily equal-weighted returns of the 10 portfolios; membership fixed within each block."""
    out = np.empty((U.n_blocks * BLOCK, N_ASSETS))
    for b in range(U.n_blocks):
        mem = _members_industry(U, sectors, b) if kind == "ind" else _members_liquidity(U, b)
        Rb = U.R0[U.rows(b)]
        for j, m in enumerate(mem):
            if len(m) == 0:
                raise ValueError(f"empty portfolio {j} in block {b}")
            out[b * BLOCK:(b + 1) * BLOCK, j] = Rb[:, m].mean(axis=1)
    cols = list(SECTORS) if kind == "ind" else [f"liq{j + 1}" for j in range(N_ASSETS)]
    return pd.DataFrame(out, index=U.dates[U.start: U.start + U.n_blocks * BLOCK], columns=cols)


# ---------------------------------------------------------------------------
# individual-stock groups (setting S-stk)
# ---------------------------------------------------------------------------
HIST_BLOCKS = 60
REFORM = 12
MIN_TRADED = 14
TOP = 200
MAX_GROUPS = 20
MIN_CAND = 50
SEED = 20261118


def stock_groups(U: Universe, b: int, bt: np.ndarray | None = None) -> list[np.ndarray]:
    """Groups formed at the end of block b from rows up to that day only."""
    bt = U.block_traded() if bt is None else bt
    f = U.rows(b).stop - 1
    cand = np.flatnonzero(U.elig[f] & (bt[b - HIST_BLOCKS + 1: b + 1] >= MIN_TRADED).all(axis=0))
    if len(cand) < MIN_CAND:
        return []
    top = cand[np.argsort(-U.liq[f, cand], kind="stable")][:TOP]
    g = min(MAX_GROUPS, len(top) // N_ASSETS)
    rng = np.random.default_rng(SEED + b)
    perm = rng.permutation(top[: g * N_ASSETS])
    return [np.sort(perm[i * N_ASSETS:(i + 1) * N_ASSETS]) for i in range(g)]


def formation_blocks(U: Universe) -> list[int]:
    return list(range(HIST_BLOCKS - 1, U.n_blocks - 1, REFORM))
