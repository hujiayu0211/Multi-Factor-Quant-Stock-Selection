"""Composite scoring: linear IC-weighted baseline and LightGBM walk-forward."""
from __future__ import annotations
import numpy as np
import pandas as pd
import lightgbm as lgb

from .ingest.schema import ALL_FACTORS
from .evaluation.metrics import ic_series


class ICWeighted:
    def __init__(self, factors=ALL_FACTORS, lookback=12, use_icir=True):
        self.factors = factors
        self.lookback = lookback
        self.use_icir = use_icir

    def score(self, panel, ret="fwd_ret"):
        ic = pd.DataFrame({f: ic_series(panel, f, ret) for f in self.factors})
        dates = ic.index
        out = []
        for i, d in enumerate(dates):
            if i < self.lookback:
                continue
            w = ic.iloc[i - self.lookback:i].mean()
            if self.use_icir:
                w = w / (ic.iloc[i - self.lookback:i].std(ddof=0) + 1e-9)
            w = w.fillna(0.0)
            x = panel.xs(d, level="date")[self.factors].fillna(0.0)
            s = x.mul(w, axis=1).sum(axis=1)
            s.index = pd.MultiIndex.from_product([[d], s.index], names=panel.index.names)
            out.append(s)
        return pd.concat(out).rename("score")


class LGBMWalkForward:
    def __init__(self, factors=ALL_FACTORS, train_window=36, min_train=24, params=None):
        self.factors = factors
        self.train_window = train_window
        self.min_train = min_train
        self.params = params or dict(
            objective="regression", n_estimators=300, learning_rate=0.02,
            num_leaves=31, max_depth=5, subsample=0.8, colsample_bytree=0.8,
            min_child_samples=100, reg_lambda=1.0, verbosity=-1, n_jobs=-1,
        )

    def score(self, panel, ret="fwd_ret"):
        dates = panel.index.get_level_values("date").unique().sort_values()
        lvl = panel.index.names
        out = []
        for i, d in enumerate(dates):
            if i < self.min_train:
                continue
            tr_dates = dates[max(0, i - self.train_window):i]
            tr = panel[panel.index.get_level_values("date").isin(tr_dates)]
            tr = tr.dropna(subset=[ret])
            te = panel.xs(d, level="date")
            Xtr, ytr = tr[self.factors].fillna(0.0), tr[ret]
            model = lgb.LGBMRegressor(**self.params)
            model.fit(Xtr, ytr)
            pred = pd.Series(model.predict(te[self.factors].fillna(0.0)), index=te.index)
            pred.index = pd.MultiIndex.from_product([[d], pred.index], names=lvl)
            out.append(pred)
        return pd.concat(out).rename("score")

    def feature_importance(self, panel, ret="fwd_ret"):
        tr = panel.dropna(subset=[ret])
        model = lgb.LGBMRegressor(**self.params)
        model.fit(tr[self.factors].fillna(0.0), tr[ret])
        return pd.Series(model.feature_importances_, index=self.factors).sort_values(ascending=False)
