import numpy as np
import pandas as pd

from src.data_generator import make_synthetic_panel
from src.factors import prepare_factors
from src.evaluation.metrics import evaluate_all, ic_series, ic_summary
from src.models import ICWeighted, LGBMWalkForward
from src.backtest import quantile_returns, market_cap_benchmark, stats


def _panel():
    return prepare_factors(make_synthetic_panel(n_stocks=300, n_months=72, seed=1))


def test_planted_factors_recovered():
    ic = evaluate_all(_panel())
    assert ic.loc["value", "mean_IC"] > 0.05
    assert ic.loc["quality", "mean_IC"] > 0.05
    assert ic.loc["size", "mean_IC"] < -0.02
    assert ic.loc["value", "t_stat"] > 3


def test_neutralization_removes_industry():
    raw = make_synthetic_panel(n_stocks=300, n_months=48, seed=2)
    neu = prepare_factors(raw, neutralize=True)

    def ind_share(df, f):
        g = df.reset_index()
        within = g.groupby("industry")[f].transform("mean")
        return 1 - (g[f] - within).var() / g[f].var()
    assert ind_share(neu, "value") < 0.05


def test_lgbm_beats_linear_on_nonlinear_signal():
    p = _panel()
    lin = ICWeighted().score(p)
    lgb = LGBMWalkForward(min_train=18, train_window=24).score(p)

    def sic(sc):
        q = p.copy(); q["s"] = sc
        return ic_summary(ic_series(q.dropna(subset=["s"]), "s"))["mean_IC"]
    assert sic(lgb) >= sic(lin) - 0.02


def test_backtest_shapes():
    p = _panel()
    sc = ICWeighted().score(p)
    top, bot, ls = quantile_returns(sc, p, q=5)
    assert len(top) > 0 and len(ls) > 0
    st = stats(top, market_cap_benchmark(p))
    assert set(["ann_return", "sharpe", "max_dd", "info_ratio"]).issubset(st)


def test_no_future_index_in_walkforward():
    p = _panel()
    dates = p.index.get_level_values("date").unique().sort_values()
    m = LGBMWalkForward(min_train=12, train_window=12)
    sc = m.score(p)
    assert sc.index.get_level_values("date").min() >= dates[12]
