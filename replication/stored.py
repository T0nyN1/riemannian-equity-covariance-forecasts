"""Stored per-period results as Parquet and JSON, and back.

The evaluation programs read pickle files. Pickle files can run code when they are opened, so the public copy holds the same
content as one Parquet file (all series) and one JSON file (structure and scalars) per test. `unpack` rebuilds the pickle
files on your own computer; run it once before the checks:

    python replication/stored.py unpack

Each row of a Parquet file is one series: `name` is its path in the nested structure, for example U5/L/qlike/ewmaE (setting,
loss table, loss, forecast), and the values are in the column of their type (f8, f4, i8, s).
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from rce.reduced import NetSummary, SquareSummary  # noqa: E402

FILES = ("gate1/g2_forecasts", "cn1/cn1_units", "cn2_holdout/cn2_units", "cf1/cf1_units", "cn3_caldet/cn3_units",
         "id1_intraday/id1_units", "us1/us1_losses", "bpz1/bpz1_losses", "ges1/ges1_losses")
KEYS = {"str": str, "int": int, "float": float, "float64": np.float64, "int64": np.int64, "bool": bool}


def flatten(x, path: str, rows: list) -> dict:
    """JSON description of x; one-dimensional data are appended to rows."""
    if isinstance(x, SquareSummary):
        return {"summary": flatten({"trace": x.tr, "sign": x.sign, "logdet": x.ld}, path, rows), "n": x.shape[1]}
    if isinstance(x, NetSummary):
        return {"portfolio": x.name, "sd": flatten(x.sd, path, rows), "versus": flatten(x.versus, path, rows)}
    if isinstance(x, dict):
        return {"dict": [[type(k).__name__, k.item() if isinstance(k, np.generic) else k, flatten(v, f"{path}/{k}" if path else str(k), rows)] for k, v in x.items()]}
    if isinstance(x, pd.DatetimeIndex):
        rows.append((path, "i8", x.asi8))
        return {"dates": len(rows) - 1, "unit": x.unit}
    if isinstance(x, np.ndarray):
        kind = x.dtype.kind
        if kind == "M":
            unit = np.datetime_data(x.dtype)[0]
            rows.append((path, "i8", x.astype("int64").ravel()))
            return {"array": len(rows) - 1, "dtype": f"datetime64[{unit}]", "shape": x.shape}
        col = {"f8": "f8", "f4": "f4", "i8": "i8", "b1": "i8"}[x.dtype.str[1:]]
        rows.append((path, col, x.ravel()))
        return {"array": len(rows) - 1, "dtype": x.dtype.str, "shape": x.shape}
    if isinstance(x, (list, tuple)):
        name = type(x).__name__
        types = {type(v) for v in x}
        if len(x) > 20 and types <= {float} or len(x) > 20 and types <= {str}:
            rows.append((path, "f8" if types == {float} else "s", x))
            return {"list": len(rows) - 1, "of": name}
        if len(x) > 20 and types == {tuple} and len({len(v) for v in x}) == 1 and all(type(e) is float for v in x for e in v):
            rows.append((path, "f8", np.array(x).ravel()))
            return {"tuples": len(rows) - 1, "k": len(x[0])}
        return {"items": [flatten(v, f"{path}/{i}", rows) for i, v in enumerate(x)], "of": name}
    if x is None or isinstance(x, (str, bool, int, float)) and not isinstance(x, np.generic):
        return {"value": x}
    if isinstance(x, np.generic):
        return {"value": x.item(), "np": x.dtype.str}
    raise TypeError(f"{path}: {type(x)}")


def rebuild(d: dict, rows: list):
    if "summary" in d:
        s = rebuild(d["summary"], rows)
        return SquareSummary(s["trace"], s["sign"], s["logdet"], d["n"])
    if "portfolio" in d:
        return NetSummary(d["portfolio"], rebuild(d["sd"], rows), rebuild(d["versus"], rows))
    if "dict" in d:
        return {KEYS[t](k): rebuild(v, rows) for t, k, v in d["dict"]}
    if "dates" in d:
        return pd.DatetimeIndex(np.asarray(rows[d["dates"]]).astype(f"datetime64[{d['unit']}]"))
    if "array" in d:
        return np.array(rows[d["array"]]).astype(d["dtype"]).reshape(d["shape"])
    if "list" in d:
        x = [v.item() if isinstance(v, np.generic) else v for v in rows[d["list"]]]
        return tuple(x) if d["of"] == "tuple" else x
    if "tuples" in d:
        return [tuple(v) for v in np.asarray(rows[d["tuples"]]).reshape(-1, d["k"]).tolist()]
    if "items" in d:
        x = [rebuild(v, rows) for v in d["items"]]
        return tuple(x) if d["of"] == "tuple" else x
    return np.dtype(d["np"]).type(d["value"]) if "np" in d else d["value"]


def write(x, stem: Path) -> None:
    rows: list = []
    tree = flatten(x, "", rows)
    types = {"f8": pa.float64(), "f4": pa.float32(), "i8": pa.int64(), "s": pa.string()}
    cols = {"name": pa.array([r[0] for r in rows])}
    for c, t in types.items():
        cols[c] = pa.array([(np.asarray(v).astype("int64") if c == "i8" else np.asarray(v) if c != "s" else v) if k == c else None for _, k, v in rows], pa.list_(t))
    stem.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(cols), stem.with_suffix(".parquet"), compression="zstd", compression_level=15, use_dictionary=False,
                   use_byte_stream_split=False)
    stem.with_suffix(".json").write_text(json.dumps(tree, separators=(",", ":"), allow_nan=True))


def read(stem: Path):
    t = pq.read_table(stem.with_suffix(".parquet"))
    cols = {c: t.column(c).combine_chunks() for c in ("f8", "f4", "i8", "s")}
    rows = []
    for i in range(t.num_rows):
        c = next(c for c in cols if cols[c][i].is_valid)
        v = cols[c][i].values
        rows.append(v.to_pylist() if c == "s" else v.to_numpy(zero_copy_only=False))
    return rebuild(json.loads(stem.with_suffix(".json").read_text()), rows)


def main() -> None:
    if sys.argv[1:] != ["unpack"]:
        raise SystemExit(__doc__)
    for f in FILES:
        stem = ROOT / "results" / f
        stem.with_suffix(".pkl").write_bytes(pickle.dumps(read(stem)))
        print(f"results/{f}.pkl")


if __name__ == "__main__":
    main()
