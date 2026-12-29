"""Share of eligible A-shares without a sector label at each CN-1 formation date (disclosure number only).

Stocks that delisted before the 2026 label file carry no industry code and never enter the sector
portfolios. Reads the 1996-2014 panel used by CN-1; computes no returns or losses.

Run: .venv/bin/python scripts/check_unlabeled_share.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from rce.cn_data import load_cn_panel  # noqa: E402
from rce.cn_universe import build_universe, load_sectors  # noqa: E402

FIRST_TARGET = 60  # run_cn1.FIRST + 1: first target block of CN-1


def main() -> None:
    U = build_universe(load_cn_panel("1996-01-01", "2014-12-31"))
    nolab = pd.isna(pd.Series(load_sectors(U.codes))).to_numpy()
    rows = [U.elig[U.formation_row(b)] for b in range(U.n_blocks)]
    share = np.array([100 * (e & nolab).sum() / e.sum() for e in rows])
    for name, s, b0 in (("all blocks", share, 0), ("target blocks", share[FIRST_TARGET:], FIRST_TARGET)):
        d = U.dates[U.rows(b0).start].date()
        print(f"{name}: n={len(s)} from {d}: min {s.min():.1f}% max {s.max():.1f}% mean {s.mean():.1f}% "
              f"median {np.median(s):.1f}% below 10%: {(s < 10).sum()}")


if __name__ == "__main__":
    main()
