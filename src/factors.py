"""Cross-sectional factor preprocessing: winsorize, z-score, neutralize."""
from __future__ import annotations
import numpy as np
import pandas as pd

from .ingest.schema import ALL_FACTORS


def _winsor(s, lo=0.01, hi=0.99):
    a, b = s.quantile(lo), s.quantile(hi)
    return s.clip(a, b)


def _z(s):
    m, sd = s.mean(), s.std(ddof=0)
    return (s - m) / sd if sd and sd > 1e-12 else s * 0.0


def _neutralize_date(g, col, size_z, on_size=True):
    y = g[col].to_numpy(float)
    ok = ~np.isnan(y)
    if ok.sum() < 20:
        return pd.Series(np.nan, index=g.index)
    ind = pd.get_dummies(g["industry"], drop_first=True).to_numpy(float)
    cols = [np.ones(len(g)), ind]
    if on_size:
        cols.append(size_z.to_numpy(float))
    X = np.column_stack(cols)
    beta, *_ = np.linalg.lstsq(X[ok], y[ok], rcond=None)
    resid = np.full(len(g), np.nan)
    resid[ok] = y[ok] - X[ok] @ beta
    return pd.Series(resid, index=g.index)


def prepare_factors(panel: pd.DataFrame, factors=ALL_FACTORS,
                    neutralize: bool = True) -> pd.DataFrame:
    out = panel.copy()
    for f in factors:
        out[f] = out.groupby(level="date")[f].transform(lambda s: _z(_winsor(s)))

    if not neutralize:
        return out

    size_z = out["size"]
    for f in factors:
        parts = []
        for d, g in out.groupby(level="date"):
            parts.append(_neutralize_date(g, f, size_z.loc[g.index], on_size=(f != "size")))
        out[f] = pd.concat(parts).groupby(level="date").transform(_z)
    return out
