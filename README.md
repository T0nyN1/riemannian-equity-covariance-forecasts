# Riemannian equity covariance forecasts: evaluation with noisy proxies

Code, pre-specified test notes and per-period results for the paper

> Yi Ni, *Evaluating Riemannian covariance forecasts with noisy proxies: intrinsic distances, level bias and forecast shape*
> (`paper/draft.pdf`).

**Question.** Forecasts of covariance matrices built on the geometry of positive-definite matrices are often ranked by the
distance that defines the geometry, measured against a realized covariance matrix. How much of their reported advantage comes
from this way of scoring?

**Finding.** The affine-invariant, Log-Euclidean and Bures–Wasserstein distances are not robust losses. They reward forecasts
whose level is too low, and geometric averages of past proxies are too low by construction. In six pre-specified tests on US and
Chinese equities, geometric smoothers win under their own distance and lose under QLIKE, and most of the QLIKE gap is level.

## Three limits of the evidence

1. **The reversal is not universal.** On the neural-network forecasts published by Bucci et al. (test BPZ-1) our prediction
   failed: networks trained with a Log-Euclidean loss are better under the squared Log-Euclidean distance *and* under QLIKE.
2. **"Loses under QLIKE" refers to realized covariance as the proxy.** In test GES-1, on public data, a likelihood of daily
   returns favours the published geodesic smoother (t between −2.49 and −2.95, below our threshold of 3), while QLIKE against
   the realized covariance matrix favours arithmetic smoothing.
3. **The test notes have no external time stamp.** They were written before the runs and kept in local files; they were not
   lodged with a registry. The date of this repository is the date of publication, not the date of the notes. For US-1 and BPZ-1
   the hashes of the notes were stored before the run, but in local files as well.

## Contents

| Path | Content |
|---|---|
| `paper/` | manuscript, bibliography, data of the figures |
| `notes/` | the notes written before each test (Chinese). Nine files are redacted copies: private messages and internal references were removed or shortened, each place is marked, and the hash of the original is given at the top. 用户 ("the user") in the notes means the author |
| `theory/` | propositions and derivations (Chinese), with internal references removed; `lean/` has a Lean 4 proof of one lemma used for Proposition 3 |
| `src/rce/` | SPD geometry, estimators, forecasting models, losses |
| `scripts/` | one program per test (`run_*.py`), exploratory analyses (`explore_*.py`), data checks |
| `results/` | per-period losses, decision files (Chinese), tables |
| `replication/` | programs that recompute the numbers of the paper from `results/` |
| `tests/` | unit tests, including tests for look-ahead |

## Check the numbers of the paper

Python 3.11; no raw data are needed.

    uv venv --python 3.11 .venv
    uv pip install --python .venv/bin/python -r requirements.txt
    .venv/bin/python replication/stored.py unpack       # rebuild the result files that the programs read
    .venv/bin/python replication/check_results.py       # decision files and tables, about a minute
    .venv/bin/python replication/check_text.py          # numbers in the text
    .venv/bin/python -m pytest -q tests

The stored series are in Parquet files, one row per series, with the structure in a JSON file of the same name;
`replication/stored.py` describes the format (`gate1/g1_dynamic.parquet` is an ordinary table). Covariance matrices and raw returns are not included. In their place are the losses,
traces and log-determinants computed from them. The daily returns of the minimum-variance portfolios are included for the US tests; for the
A-share tests there are only their standard deviations and the test statistics, so the decision file of the first test (`gate1/g2_decision.md`)
cannot be regenerated here, while the numbers of that test in the paper can be recomputed.

| Test | Note | Program | Results |
|---|---|---|---|
| G | `preregistration_gate1.md` | `run_g1_sim.py`, `run_g2.py` | `gate1/` |
| CN-1 | `preregistration_cn1.md` | `run_cn1.py` | `cn1/` |
| CN-2, hold-out | `preregistration_cn2_holdout.md` | `run_cn1.py --holdout` | `cn2_holdout/` |
| CF-1, hold-out | `preregistration_cf1.md` | `run_cf1.py` | `cf1/` |
| CN-3 | `preregistration_cn3_caldet.md` | `run_cn3.py` | `cn3_caldet/` |
| ID-1 | `preregistration_id1_intraday.md` | `run_id1.py` | `id1_intraday/` |
| US-1 | `preregistration_us1.md` | `run_us1.py` | `us1/` |
| BPZ-1 | `preregistration_bpz1.md` and two addenda | `run_bpz1.py --real` | `bpz1/` |
| GES-1 | `preregistration_ges1.md` | `run_ges1.py --real` | `ges1/` |
| Simulation of shapes | `design_sim_shape.md` | `run_sim_shape.py` | `sim_shape/` |

All hold-out data have been used. Running a test again reproduces a result; it is not a new test. After the runs, the evaluation part of
`run_id1.py` and `frobenius_table.py` was changed so that it also works without the covariance matrices, with identical output, and
`run_ges1.py` got an option that rewrites its tables from the stored losses. Paths and a few comments were edited for this copy;
`run_us1.py` and `run_bpz1.py`, whose hashes were stored before their runs, were not touched.

### What does not work from this copy

- A full rerun from raw data has not been done since the tests, and the raw data are not here. It would also need R (to read the
  file of realized covariance matrices of US-1), the A-share panels made by `build_cn_panel` in `src/rce/cn_data.py`, and for
  `run_bpz1.py --real` a list of file hashes, `data/raw/bucci_geohar/blobs.json`, that is not included.
- `run_g2.py --eval-only` needs the covariance matrices. `--eval-only` in the other programs overwrites the decision files.
- `results/bpz1/SHA256SUMS.txt` lists the original result file; the file rebuilt by `stored.py` has the same content but another hash.
  `results/us1_prerun_hashes.txt` refers to the unredacted note, whose hash is given at the top of the redacted one.
- Some notes and comments mention reports (`*_report.md`) and working files that are not included.
- The comparison of the A-share daily files with the vendor's sample records is not included, because it contains those records.

## Data

No third-party data are distributed here.

| Data | Tests | Source |
|---|---|---|
| Daily portfolio returns | G, CF-1 | Kenneth R. French Data Library; `scripts/download_french.py` |
| A-share daily prices | CN-1 to CN-3, ID-1 | originally Tushare Pro; we used a copy obtained from a third party |
| Industry codes | the same | BaoStock, labels as of 2026 |
| A-share one-minute bars, 2025–2026 | ID-1 | vendor not documented |
| Realized covariance matrices and network forecasts, 50 US stocks | US-1, BPZ-1 | github.com/C4ntor/GeoHAR-SPDNet, commit `6939e53` |
| Realized covariance matrices, Dow Jones stocks | GES-1 | data archive of the *Journal of Applied Econometrics*: Noureldin, Shephard and Sheppard (2012); Chiriac and Voev (2011) |
| Code of the geodesic smoother | GES-1 | github.com/peiwenjiang6-afk/GES_OTGroup, commit `d5439fe` (MIT) |

The A-share programs look for their files in `data/raw/cn_a_share`, or in the directory named by the environment variable
`RCE_CN_SOURCE`.

## Use of AI

The code, the analysis and the text were produced with Claude (Anthropic) under the direction of the author, who takes
responsibility for the content.

## Licence

The code is under the MIT licence (`LICENSE`). The manuscript, the notes and the derivations are copyright of the author. The licence does
not cover third-party data.
