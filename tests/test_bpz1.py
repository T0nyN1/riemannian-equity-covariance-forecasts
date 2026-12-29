"""BPZ-1: batched losses, alignment checks and the guard against running without the files."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import run_bpz1 as b  # noqa: E402
from rce.evaluate import LOSSES  # noqa: E402


@pytest.fixture(scope="module")
def data():
    return b.read_synthetic(null=False, N=6, T=300)


def test_batched_losses_equal_reference(data):
    Y, F = data
    H, N = F[6][:40], Y.shape[1]
    got = b.losses(H, Y[:40], b.fun(Y[:40], np.log))
    for ln, div in (("qlike", 1), ("frob2", 1), ("le2", N), ("airm2", N)):
        ref = np.array([LOSSES[ln](h, y) for h, y in zip(H, Y)]) / div
        assert np.allclose(got[ln], ref, rtol=1e-8), ln


def test_alignment_accepts_good_and_rejects_shifted_or_shuffled(data):
    Y, F = data
    assert b.align(F[4], Y)["pass"]
    assert not b.align(Y, Y)["pass"]                       # peak on the same day: uses the target
    assert not b.align(np.roll(Y, -2, axis=0), Y)["pass"]  # future information
    p = np.array([3, 4, 5, 0, 1, 2])
    assert not b.align(F[4][:, p][:, :, p], Y)["pass"]


def test_kappa_is_causal():
    q = np.random.default_rng(0).random(400)
    q2 = q.copy()
    q2[300:] += 5
    a, c = b.kappa(q), b.kappa(q2)
    assert np.isnan(a[:250]).all() and np.allclose(a[250:301], c[250:301]) and a[250] == pytest.approx(q[:250].mean())


def test_real_run_refuses_without_all_files():
    if all((b.RAW / f"{v}.csv").exists() for v in b.FILES.values()):
        pytest.skip("all forecast files are present")
    with pytest.raises(SystemExit, match="user's yes"):
        b.read_real()


META = {"tag": "test", "at": "", "sha": {}}


def break_model(F, *ks):
    """Shuffle the assets of the given files so that the alignment check excludes them."""
    p = np.array([3, 4, 5, 0, 1, 2])
    return {k: (H[:, p][:, :, p] if k in ks else H) for k, H in F.items()}


def test_two_lost_pairs_stop_before_any_loss(data, monkeypatch):
    Y, F = data
    monkeypatch.setattr(b, "losses", lambda *a: pytest.fail("a loss was computed"))
    u = b.run(Y, break_model(F, 6, 7), META)
    assert u["L"] == {}
    text, D = b.report(u["L"], u["Y"], u["checks"], u["meta"])
    assert D == {"stopped": True} and "没有计算任何损失" in text


def test_one_lost_pair_needs_all_three(data):
    Y, F = data
    u = b.run(Y, break_model(F, 6), META)
    assert 6 not in u["L"] and len(b.main_pairs(u["checks"])) == 3
    r = {m: {"x": np.random.default_rng(m).normal(0, 1, 400) + (5 if m in (9, 12) else 0)} for m in (9, 7, 12, 10, 15, 13)}
    v = b.verdict(r, ((9, 7), (12, 10), (15, 13)), b.get("x"), 1)
    assert v["ok"] and v["agree"] == 2 and v["verdict"].startswith("合并成立")


def test_missing_values_exclude_the_model_and_non_pd_days_drop_everywhere(data):
    Y, F = data
    H = F[4].copy()
    H[7, 0, 0] = np.nan
    assert not b.align(H, Y)["pass"]
    H = F[4].copy()
    H[7] = -H[7]
    r = b.losses(H, Y, b.fun(Y, np.log))
    for k in ("qlike", "le2", "airm2", "ltr", "ld", "frob2"):
        assert np.flatnonzero(np.isnan(r[k])).tolist() == [7], k


def test_flags_and_blobs(tmp_path):
    for bad in ([], ["--null"], ["--sythetic"], ["--real", "--null"], ["--real", "--synthetic"], ["--real", "x"]):
        with pytest.raises(SystemExit, match="exactly one"):
            b.main(bad)
    (tmp_path / "a").write_bytes(b"hello\n")
    assert b.git_blob(tmp_path / "a") == "ce013625030ba8dba906f756967f9e9ca394464a"  # git hash-object


def fake(le, ql, tr, ld, b3=None, frob=0.0):
    v = lambda t, ok: {"t": t, "ok": ok, "agree": 4, "against": 0, "verdict": "确认" if ok else "未确认"}  # noqa: E731
    d = {"B1_LE2": v(le, le <= -3), "B1_QLIKE": v(ql, ql >= 3), "B2_log_trace": v(tr, tr <= -3), "B2s_log_det": v(ld, ld <= -3), "frob2": (0.0, frob)}
    d["B1"] = le <= -3 and ql >= 3
    d["B3"] = {"verdict": "不适用"} if b3 is None else {**v(b3, b3 <= -3), "share_removed": 0.7}
    return d


B4 = {"over": [], "near": [], "missing": []}


@pytest.mark.parametrize("args, want, ban", [
    ((-5, 5, -5, -5, -5), ("差距大半是水平", "度量反转成立", "迹和行列式都是", "一半以上"), ("没有",)),
    ((-5, 5, -1, -5, -5), ("度量反转成立", "补充统计量"), ("差距大半是水平",)),
    ((-5, 5, -5, -1, 0), ("行列式没有显著更低", "没有证据支持水平解释一半以上"), ("差距大半是水平",)),
    ((-5, 5, -5, -5, 4), ("不到一半",), ("差距大半是水平",)),
    ((-5, 2.5, -5, -5), ("没有发现显著差别", "没有达到事先定的门槛"), ("度量反转成立",)),
    ((-5, -5, -5, -5), ("两种损失下都更好",), ("度量反转成立",)),
    ((0, 5, -5, -5, -5), ("不是度量反转",), ("度量反转成立",)),
    ((0, -5, 0, 0), ("没有发现反转", "反而更好", "没有证据显示"), ("度量反转成立",)),
    ((0, 0, 5, 0), ("水平反而更高",), ("没有证据显示训练损失",)),
    ((-5, 5, -5, 5, -5), ("度量反转成立", "方向相反", "不能概括"), ("差距大半是水平", "和理论相反", "压低水平")),
    ((-5, 5, 5, -5, -5), ("未确认", "方向相反", "和命题 1 一致"), ("差距大半是水平", "和理论相反")),
    ((-5, 5, 0, 5, -5), ("行列式反而更高",), ("差距大半是水平",)),
    ((5, 0, 0, 0), ("反而显著更差",), ("度量反转成立",)),
])
def test_every_outcome_has_its_registered_sentence(args, want, ban):
    text = "\n".join(x for x in b.wording(fake(*args), B4) if not x.startswith(("对照", "B4")))
    assert all(w in text for w in want) and not any(w in text for w in ban), text


def test_unclean_contrast_and_b4_sentences():
    assert "训练得好坏不同" in "\n".join(b.wording(fake(-5, 5, -5, -5, -5, frob=-2.1), B4))
    t = "\n".join(b.wording(fake(0, 0, 0, 0), {"over": ["n1"], "near": ["n2"], "missing": ["DCC50"]}))
    assert "例外：n1" in t and "n2" in t and "DCC50" in t


def test_reading_errors_stop_and_few_missing_values_do_not(tmp_path):
    import pandas as pd
    x = np.random.default_rng(0).random((30, 1275))
    ok, short, semi, few = (tmp_path / f"{n}.csv" for n in ("ok", "short", "semi", "few"))
    pd.DataFrame(x).to_csv(ok, index=False)
    pd.DataFrame(x).to_csv(short, index=False, header=False)           # the first day is eaten as a header
    pd.DataFrame(x).to_csv(semi, index=False, sep=";", decimal=",")    # wrong format for files 4-19
    y = x.copy()
    y[3, 2] = np.nan
    pd.DataFrame(y).to_csv(few, index=False)
    assert b.read_file(ok, 4, (30, 1275)).shape == (30, 50, 50)
    for bad in (short, semi):
        with pytest.raises(SystemExit, match="reading error"):
            b.read_file(bad, 4, (30, 1275))
    assert np.isnan(b.read_file(few, 4, (30, 1275))).any()
