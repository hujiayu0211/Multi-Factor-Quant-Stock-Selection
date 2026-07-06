"""Synthetic panel with a known planted factor structure (smoke tests only)."""
from __future__ import annotations
import numpy as np
import pandas as pd

from .ingest.schema import ALL_FACTORS


def make_synthetic_panel(n_stocks=400, n_months=96, n_ind=11, seed=0,
                         ar_phi=0.85, noise=0.06):
    rng = np.random.default_rng(seed)
    dates = pd.period_range("2015-01", periods=n_months, freq="M").to_timestamp("M")
    codes = [f"S{i:04d}" for i in range(n_stocks)]
    ind = rng.integers(0, n_ind, size=n_stocks)

    nf = len(ALL_FACTORS)
    expo = np.zeros((n_months, n_stocks, nf))
    expo[0] = rng.standard_normal((n_stocks, nf))
    for t in range(1, n_months):
        expo[t] = ar_phi * expo[t - 1] + np.sqrt(1 - ar_phi ** 2) * rng.standard_normal((n_stocks, nf))

    idx = {f: i for i, f in enumerate(ALL_FACTORS)}
    ind_eff = rng.standard_normal((n_months, n_ind)) * 0.015
    betas = {"value": 0.020, "quality": 0.018, "size": -0.012, "low_vol": 0.010}

    rows = []
    for t in range(n_months):
        e = expo[t]
        base = sum(b * e[:, idx[f]] for f, b in betas.items())
        nonlinear = 0.022 * (e[:, idx["momentum"]] * (e[:, idx["quality"]] > 0))
        fwd = base + nonlinear + ind_eff[t, ind] + rng.standard_normal(n_stocks) * noise
        for j, cd in enumerate(codes):
            rows.append((dates[t], cd, *e[j], fwd[j], str(ind[j]), 1e9))

    cols = ["date", "code"] + ALL_FACTORS + ["fwd_ret", "industry", "total_mv"]
    return pd.DataFrame(rows, columns=cols).set_index(["date", "code"]).sort_index()


PLANTED = {"value": "+", "quality": "+", "size": "-", "low_vol": "+",
           "momentum": "nonlinear(x quality)"}
