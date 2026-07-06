"""Rank-IC time series, ICIR, and factor decay curves."""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from ..ingest.schema import ALL_FACTORS


def ic_series(panel, factor, ret="fwd_ret"):
    def _ic(g):
        v = g[[factor, ret]].dropna()
        if len(v) < 20 or v[factor].std() < 1e-12:
            return np.nan
        return spearmanr(v[factor], v[ret]).correlation
    return panel.groupby(level="date").apply(_ic).rename(factor)


def ic_summary(ic):
    ic = ic.dropna()
    mean, sd = ic.mean(), ic.std(ddof=0)
    return {
        "mean_IC": mean,
        "ICIR": mean / sd if sd > 1e-12 else np.nan,
        "IR_annual": (mean / sd) * np.sqrt(12) if sd > 1e-12 else np.nan,
        "t_stat": mean / (sd / np.sqrt(len(ic))) if sd > 1e-12 else np.nan,
        "IC>0": (ic > 0).mean(),
        "n": len(ic),
    }


def evaluate_all(panel, factors=ALL_FACTORS, ret="fwd_ret"):
    rows = {f: ic_summary(ic_series(panel, f, ret)) for f in factors}
    df = pd.DataFrame(rows).T
    return df.reindex(df["mean_IC"].abs().sort_values(ascending=False).index)


def factor_decay(panel, factor, max_h=6):
    wide_f = panel[factor].unstack(level=1)
    wide_r = panel["fwd_ret"].unstack(level=1)
    dates = wide_f.index
    out = {}
    for h in range(1, max_h + 1):
        ics = []
        for i in range(len(dates) - h + 1):
            f = wide_f.iloc[i]
            r = wide_r.iloc[i + h - 1]
            j = f.dropna().index.intersection(r.dropna().index)
            if len(j) > 20 and f[j].std() > 1e-12:
                ics.append(spearmanr(f[j], r[j]).correlation)
        out[h] = np.nanmean(ics) if ics else np.nan
    return pd.Series(out, name=factor)
