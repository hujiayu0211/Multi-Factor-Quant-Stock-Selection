"""End-to-end pipeline: factors -> IC/ICIR/decay -> composite models -> backtest."""
from __future__ import annotations
import argparse
import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.ingest.build_panel import build_panel
from src.ingest.schema import ALL_FACTORS
from src.data_generator import make_synthetic_panel
from src.factors import prepare_factors
from src.evaluation.metrics import evaluate_all, factor_decay, ic_series, ic_summary
from src.models import ICWeighted, LGBMWalkForward
from src.backtest import quantile_returns, market_cap_benchmark, stats, cum_curve

FIG = "figures"
OUT = "outputs"


def load_index_benchmark(raw_dir):
    from src.ingest.schema import TRD_INDEX, BENCHMARK_INDEX
    c = TRD_INDEX
    d = pd.read_csv(os.path.join(raw_dir, "trd_index.csv"), dtype=str)
    d = d[d[c["code"]] == BENCHMARK_INDEX].copy()
    d["date"] = pd.to_datetime(d[c["date"]], errors="coerce")
    d["ret"] = pd.to_numeric(d[c["ret"]], errors="coerce")
    m = (1 + d.set_index("date")["ret"]).resample("ME").prod() - 1
    return m.rename("hs300")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=None, help="CSMAR raw dir; omit for synthetic")
    ap.add_argument("--cache", default=None, help="cached panel pickle")
    args = ap.parse_args()

    os.makedirs(FIG, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)

    if args.cache and os.path.exists(args.cache):
        panel = pd.read_pickle(args.cache)
        source = "csmar"
    elif args.raw:
        panel = build_panel(args.raw)
        source = "csmar"
    else:
        panel = make_synthetic_panel()
        source = "synthetic"
    print(f"[{source}] panel {panel.shape}, "
          f"{panel.index.get_level_values(0).nunique()} months, "
          f"{panel.index.get_level_values(1).nunique()} stocks")

    prepped = prepare_factors(panel, neutralize=True)

    ic_table = evaluate_all(prepped)
    print("\nFactor IC / ICIR:\n", ic_table.round(4))
    ic_table.round(6).to_csv(f"{OUT}/factor_ic.csv")

    decay = pd.DataFrame({f: factor_decay(prepped, f, 6) for f in ALL_FACTORS})
    decay.round(6).to_csv(f"{OUT}/factor_decay.csv")

    lin = ICWeighted().score(prepped)
    lgbm_model = LGBMWalkForward()
    lgbm = lgbm_model.score(prepped)

    def score_ic(sc):
        p = prepped.copy(); p["s"] = sc
        return ic_summary(ic_series(p.dropna(subset=["s"]), "s"))
    lin_ic, lgb_ic = score_ic(lin), score_ic(lgbm)

    bench_cap = market_cap_benchmark(prepped)
    bench = bench_cap
    if source == "csmar" and args.raw:
        try:
            hs = load_index_benchmark(args.raw)
            bench = hs.reindex(bench_cap.index).fillna(bench_cap)
        except Exception:
            pass

    lin_top, lin_bot, lin_ls = quantile_returns(lin, prepped, q=5, cap_weight=True)
    lgb_top, lgb_bot, lgb_ls = quantile_returns(lgbm, prepped, q=5, cap_weight=True)

    results = {
        "source": source,
        "n_months": int(panel.index.get_level_values(0).nunique()),
        "n_stocks": int(panel.index.get_level_values(1).nunique()),
        "composite_ic": {"linear": lin_ic, "lgbm": lgb_ic},
        "linear_top_quintile": stats(lin_top, bench),
        "linear_long_short": stats(lin_ls),
        "lgbm_top_quintile": stats(lgb_top, bench),
        "lgbm_long_short": stats(lgb_ls),
        "benchmark": stats(bench),
        "lgbm_importance": lgbm_model.feature_importance(prepped).to_dict(),
    }
    with open(f"{OUT}/results.json", "w") as f:
        json.dump(results, f, indent=2, default=float)

    print("\nComposite comparison:")
    print(f"  linear  IC={lin_ic['mean_IC']:.4f} ICIR={lin_ic['ICIR']:.3f} "
          f"top-Q Sharpe={stats(lin_top, bench)['sharpe']:.2f} LS Sharpe={stats(lin_ls)['sharpe']:.2f}")
    print(f"  lgbm    IC={lgb_ic['mean_IC']:.4f} ICIR={lgb_ic['ICIR']:.3f} "
          f"top-Q Sharpe={stats(lgb_top, bench)['sharpe']:.2f} LS Sharpe={stats(lgb_ls)['sharpe']:.2f}")

    _plots(ic_table, decay, lin_top, lgb_top, bench, lin_ls, lgb_ls, source)
    print(f"\nwrote {OUT}/results.json and figures/")


def _plots(ic_table, decay, lin_top, lgb_top, bench, lin_ls, lgb_ls, source):
    plt.rcParams.update({"figure.dpi": 130, "font.size": 9})

    fig, ax = plt.subplots(figsize=(7, 4))
    s = ic_table["mean_IC"].sort_values()
    ax.barh(s.index, s.values, color=["#b2182b" if v < 0 else "#2166ac" for v in s.values])
    ax.axvline(0, color="k", lw=0.8)
    ax.set_title(f"Factor mean rank-IC ({source})"); ax.set_xlabel("mean IC")
    fig.tight_layout(); fig.savefig(f"{FIG}/factor_ic.png", bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for f in decay.columns:
        ax.plot(decay.index, decay[f], marker="o", ms=3, label=f)
    ax.axhline(0, color="k", lw=0.6, ls="--")
    ax.set_title("Factor decay (IC vs horizon)"); ax.set_xlabel("horizon (months)"); ax.set_ylabel("mean IC")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout(); fig.savefig(f"{FIG}/factor_decay.png", bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(cum_curve(lin_top).index, cum_curve(lin_top).values, label="Linear top-Q")
    ax.plot(cum_curve(lgb_top).index, cum_curve(lgb_top).values, label="LightGBM top-Q")
    b = bench.reindex(cum_curve(lin_top).index)
    ax.plot(cum_curve(b).index, cum_curve(b).values, label="Benchmark", color="gray", ls="--")
    ax.set_title("Top-quintile cumulative return"); ax.set_ylabel("growth of 1"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{FIG}/cumulative_topq.png", bbox_inches="tight"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(cum_curve(lin_ls).index, cum_curve(lin_ls).values, label="Linear L/S")
    ax.plot(cum_curve(lgb_ls).index, cum_curve(lgb_ls).values, label="LightGBM L/S")
    ax.axhline(1, color="k", lw=0.6, ls="--")
    ax.set_title("Long-short (Q5 minus Q1) cumulative return"); ax.set_ylabel("growth of 1"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{FIG}/cumulative_long_short.png", bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()
