# Data dictionary

The panel is rebuilt from standard **CSMAR** exports. Raw vendor files are **not**
redistributed here; place them in a local directory and pass it via `--raw`. A small
synthetic sample (`sample_synthetic.csv`) is included so the code can be run without
the licensed data.

All ingestion logic lives in [`src/ingest/build_panel.py`](../src/ingest/build_panel.py);
column names are centralised in [`src/ingest/schema.py`](../src/ingest/schema.py).

## Expected raw files

| File in `--raw` dir | CSMAR table | Key columns used | Feeds |
|---|---|---|---|
| `trd_mnth.csv` | Monthly stock returns (TRD_Mnth) | `Stkcd`, `Trdmnt`, `Mretwd`, `Msmvttl`, `Msmvosd`, `Mnvaltrd` | fwd_ret, size, liquidity, momentum |
| `fs_combas.csv` | Balance sheet (FS_Combas) | `A001000000`, `A002000000`, `A003000000` | value (B/P), leverage |
| `fs_comins.csv` | Income statement (FS_Comins) | `B001101000`, `B001201000`, `B002000000` | value (E/P, S/P), gross profitability |
| `fs_comscfi.csv` | Cash flow (FS_Comscfi) | `D000100000` | value (CF/P) |
| `fi_indicators.csv` | Financial indicators (FI_T5) | `F050201B`, `F050501B` | quality (ROA, ROE) |
| `risk_factors.csv` | Individual risk factors, 250-day (STK_MKT_STKBTAL) | `Volatility`, `Beta2`, `NonSysRisk2` | low_vol, low_beta, idio_vol |
| `industry.csv` | Listed-company annual info (STK_LISTEDCOINFOANL) | `IndustryCode` | industry (level-1) for neutralization |
| `listing_state.csv` | Listed-company annual info (STK_LISTEDCOINFOANL) | `LISTINGDATE`, `LISTINGSTATE` | universe, delisting, ST filter |
| `trd_index.csv` | Index returns (TRD_Index) | `Indexcd`, `Trddt`, `Retindex` | CSI 300 benchmark |

`industry.csv` and `listing_state.csv` are two field selections from the same CSMAR
table; export both field sets and merge on `Symbol` + year.

## Point-in-time handling

CSMAR financial-statement tables carry the accounting period-end (`Accper`) but not a
usable first-announcement date. To prevent look-ahead, fundamentals use annual reports
only and become available at the **statutory disclosure deadline** (end of April of the
following year). A report for fiscal year `Y` is used from `Y+1-04-30` until the next
annual report replaces it. This is conservative: real disclosures are typically earlier,
so no future information can leak into a factor value.

## Cleaning applied in ingest

- Consolidated statements only (`Typrep == A`).
- Drop the duplicate opening-balance rows (`Accper` month == 1).
- Drop financial-industry firms (industry level-1 == `J`).
- Drop contemporaneous ST / *ST firm-years.
- Require at least 6 months since listing and a valid next-month return.
- Winsorize every factor cross-sectionally at the 1st / 99th percentiles.

## Panel schema (output of `build_panel`)

MultiIndex `(date, code)`; one row per stock-month. Columns:
`value, quality, momentum, liquidity, size, low_vol, low_beta, idio_vol, fwd_ret, industry, total_mv`.
