import numpy as np

from rce.reduced import summarize_portfolios
from rce.stats import hac_tstat


def test_portfolio_summary_gives_the_statistics_of_the_series():
    r = np.random.default_rng(0)
    g = {m: {"net": r.standard_normal(300), "gross": None, "turnover": r.random(10)} for m in "abc"}
    s = summarize_portfolios(g)
    assert "gross" not in s["a"] and s["a"]["net"].std() == g["a"]["net"].std()
    assert hac_tstat(s["a"]["net"] ** 2 - s["b"]["net"] ** 2, 21) == hac_tstat(g["a"]["net"] ** 2 - g["b"]["net"] ** 2, 21)
