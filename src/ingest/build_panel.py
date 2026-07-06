"""Assemble the point-in-time factor panel from raw CSMAR exports."""
from __future__ import annotations
import os
import numpy as np
import pandas as pd

from . import schema as S


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def _pad(s):
    return s.astype(str).str.strip().str.zfill(6)


def _zc(df, cols):
    def z(x):
        m, sd = x.mean(), x.std(ddof=0)
        return (x - m) / sd if sd and sd > 1e-12 else x * 0.0
    return pd.concat([df.groupby(level="date")[c].transform(z) for c in cols], axis=1)


def _load_monthly(raw):
    c = S.TRD_MNTH
    df = pd.read_csv(os.path.join(raw, "trd_mnth.csv"), dtype=str)
    df = df.rename(columns={c["code"]: "code", c["month"]: "ym"})
    df["code"] = _pad(df["code"])
    df["date"] = pd.PeriodIndex(df["ym"], freq="M").to_timestamp("M")
    for k in ["close", "amount", "float_mv", "total_mv", "ret"]:
        df[k] = _num(df[c[k]])
    df = df[["code", "date", "close", "amount", "float_mv", "total_mv", "ret"]]
    df = df.sort_values(["code", "date"]).reset_index(drop=True)

    df["fwd_ret"] = df.groupby("code")["ret"].shift(-1)
    df["size"] = np.log(df["total_mv"] * 1000.0)
    df["liquidity"] = df["amount"] / (df["float_mv"] * 1000.0)

    logr = np.log1p(df["ret"])
    cum = logr.groupby(df["code"]).cumsum()
    df["momentum"] = np.exp(cum.groupby(df["code"]).shift(1)
                            - cum.groupby(df["code"]).shift(12)) - 1.0
    return df


def _load_annual_fundamentals(raw):
    def annual(path, cols, keep):
        d = pd.read_csv(path, dtype=str)
        d = d[d[cols["typrep"]] == S.CONSOLIDATED].copy()
        d["code"] = _pad(d[cols["code"]])
        d["accper"] = pd.to_datetime(d[cols["accper"]], errors="coerce")
        d = d[d["accper"].dt.month == 12]
        d["fy"] = d["accper"].dt.year
        for k, src in keep.items():
            d[k] = _num(d[cols[src]])
        return d[["code", "fy"] + list(keep)]

    bs = annual(os.path.join(raw, "fs_combas.csv"), S.FS_COMBAS,
                {"assets": "assets", "liab": "liab", "equity": "equity"})
    ins = annual(os.path.join(raw, "fs_comins.csv"), S.FS_COMINS,
                 {"revenue": "revenue", "cogs": "cogs", "net_profit": "net_profit"})
    cf = annual(os.path.join(raw, "fs_comscfi.csv"), S.FS_COMSCFI, {"ocf": "ocf"})
    fi = annual(os.path.join(raw, "fi_indicators.csv"), S.FI_IND,
                {"roe": "roe", "roa": "roa"})

    f = bs.merge(ins, on=["code", "fy"], how="outer") \
          .merge(cf, on=["code", "fy"], how="outer") \
          .merge(fi, on=["code", "fy"], how="outer")
    f["gp_a"] = (f["revenue"] - f["cogs"]) / f["assets"]
    f["leverage"] = f["liab"] / f["assets"]
    return f


def _avail_fy(date):
    return np.where(date.dt.month >= (S.STATUTORY_LAG_MONTHS + 1),
                    date.dt.year - 1, date.dt.year - 2)


def _load_risk(raw):
    c = S.RISK
    parts = []
    reader = pd.read_csv(os.path.join(raw, "risk_factors.csv"), dtype=str,
                         usecols=[c["code"], c["date"], c["vol"], c["beta"], c["idio"]],
                         chunksize=1_000_000)
    for ch in reader:
        ch["code"] = _pad(ch[c["code"]])
        ch["dt"] = pd.to_datetime(ch[c["date"]], errors="coerce")
        ch["date"] = ch["dt"].dt.to_period("M").dt.to_timestamp("M")
        for k in ["vol", "beta", "idio"]:
            ch[k] = _num(ch[c[k]]).astype("float32")
        ch = ch.sort_values(["code", "dt"]).groupby(["code", "date"], as_index=False).tail(1)
        parts.append(ch[["code", "date", "dt", "vol", "beta", "idio"]])
    d = pd.concat(parts, ignore_index=True)
    d = d.sort_values(["code", "dt"]).groupby(["code", "date"], as_index=False).tail(1)
    d["low_vol"] = -d["vol"]
    d["low_beta"] = -d["beta"]
    d["idio_vol"] = -d["idio"]
    return d[["code", "date", "low_vol", "low_beta", "idio_vol"]]


def _load_industry(raw):
    c = S.INDUSTRY
    d = pd.read_csv(os.path.join(raw, "industry.csv"), dtype=str)
    d["code"] = _pad(d[c["code"]])
    d["year"] = pd.to_datetime(d[c["end"]], errors="coerce").dt.year
    d["industry"] = d[c["ind_code"]].str[0]
    return d[["code", "year", "industry"]].dropna()


def _load_listing(raw):
    c = S.LISTING
    d = pd.read_csv(os.path.join(raw, "listing_state.csv"), dtype=str)
    d["code"] = _pad(d[c["code"]])
    d["year"] = pd.to_datetime(d[c["end"]], errors="coerce").dt.year
    d["list_date"] = pd.to_datetime(d[c["list_date"]], errors="coerce")
    d["is_st"] = d[c["state"]].str.contains("ST", na=False)
    return d[["code", "year", "list_date", "is_st"]]


def build_panel(raw_dir: str) -> pd.DataFrame:
    m = _load_monthly(raw_dir)
    m["year"] = m["date"].dt.year
    m["avail_fy"] = _avail_fy(m["date"])

    fund = _load_annual_fundamentals(raw_dir)
    m = m.merge(fund, left_on=["code", "avail_fy"], right_on=["code", "fy"], how="left")

    mv = m["total_mv"] * 1000.0
    m["bp"] = m["equity"] / mv
    m["ep"] = m["net_profit"] / mv
    m["sp"] = m["revenue"] / mv
    m["cfp"] = m["ocf"] / mv

    ind = _load_industry(raw_dir)
    m = m.merge(ind, on=["code", "year"], how="left")
    lst = _load_listing(raw_dir)
    m = m.merge(lst, on=["code", "year"], how="left")

    m = m.set_index(["date", "code"]).sort_index()

    m["value"] = _zc(m, ["bp", "ep", "sp", "cfp"]).mean(axis=1)
    m["neg_leverage"] = -m["leverage"]
    m["quality"] = _zc(m, ["roe", "gp_a", "neg_leverage"]).mean(axis=1)

    risk = _load_risk(raw_dir).set_index(["date", "code"])
    m = m.join(risk, how="left")

    age_days = (m.index.get_level_values("date") - m["list_date"]).dt.days
    months_listed = age_days / 30.44
    keep = (
        m["fwd_ret"].notna()
        & (m["total_mv"] > 0)
        & (months_listed >= S.MIN_MONTHS_LISTED)
        & m["industry"].notna()
        & ~m["industry"].isin(S.DROP_INDUSTRY_L1)
        & ~m["is_st"].fillna(False)
    )
    panel = m[keep].copy()
    cols = S.ALL_FACTORS + ["fwd_ret", "industry", "total_mv"]
    return panel[cols]
