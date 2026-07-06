"""Vectorized quantile-portfolio backtest with benchmark-relative metrics."""
from __future__ import annotations
import numpy as np
import pandas as pd


def quantile_returns(score, panel, ret="fwd_ret", q=5, cap_weight=False):
    df = panel[[ret, "total_mv"]].copy()
    df["score"] = score
    df = df.dropna(subset=["score", ret])
    top, bot, ls = {}, {}, {}
    for d, g in df.groupby(level="date"):
        n = len(g)
        if n < q * 5:
            continue
        g = g.sort_values("score")
        k = n // q
        lo, hi = g.iloc[:k], g.iloc[-k:]

        def wret(x):
            if cap_weight:
                w = x["total_mv"] / x["total_mv"].sum()
                return float((x[ret] * w).sum())
            return float(x[ret].mean())
        bot[d], top[d] = wret(lo), wret(hi)
        ls[d] = top[d] - bot[d]
    return (pd.Series(top).sort_index().rename("top"),
            pd.Series(bot).sort_index().rename("bottom"),
            pd.Series(ls).sort_index().rename("long_short"))


def market_cap_benchmark(panel, ret="fwd_ret"):
    df = panel[[ret, "total_mv"]].dropna()
    def w(g):
        wt = g["total_mv"] / g["total_mv"].sum()
        return float((g[ret] * wt).sum())
    return df.groupby(level="date").apply(w).rename("benchmark")


def stats(port, bench=None, ppy=12):
    p = port.dropna()
    ann = p.mean() * ppy
    vol = p.std(ddof=0) * np.sqrt(ppy)
    cum = (1 + p).cumprod()
    dd = (cum / cum.cummax() - 1).min()
    out = {"ann_return": ann, "ann_vol": vol,
           "sharpe": ann / vol if vol > 1e-12 else np.nan, "max_dd": dd}
    if bench is not None:
        b = bench.reindex(p.index)
        a = (p - b).dropna()
        te = a.std(ddof=0) * np.sqrt(ppy)
        out["ann_excess"] = a.mean() * ppy
        out["info_ratio"] = (a.mean() * ppy) / te if te > 1e-12 else np.nan
    return out


def cum_curve(port):
    return (1 + port.dropna()).cumprod()
