"""Raw CSMAR column names and the canonical factor set."""

FACTORS = ["value", "quality", "momentum", "liquidity", "size"]
RISK_FACTORS = ["low_vol", "low_beta", "idio_vol"]
ALL_FACTORS = FACTORS + RISK_FACTORS

TRD_MNTH = dict(
    code="Stkcd", month="Trdmnt", close="Mclsprc", amount="Mnvaltrd",
    float_mv="Msmvosd", total_mv="Msmvttl", ret="Mretwd",
)

TRD_INDEX = dict(code="Indexcd", date="Trddt", ret="Retindex")
BENCHMARK_INDEX = "000300"

FS_COMBAS = dict(code="Stkcd", accper="Accper", typrep="Typrep",
                 assets="A001000000", liab="A002000000", equity="A003000000")
FS_COMINS = dict(code="Stkcd", accper="Accper", typrep="Typrep",
                 revenue="B001101000", cogs="B001201000", net_profit="B002000000")
FS_COMSCFI = dict(code="Stkcd", accper="Accper", typrep="Typrep", ocf="D000100000")
FI_IND = dict(code="Stkcd", accper="Accper", typrep="Typrep",
              roa="F050201B", roe="F050501B")

RISK = dict(code="Symbol", date="TradingDate", vol="Volatility",
            beta="Beta2", idio="NonSysRisk2")

LISTING = dict(code="Symbol", end="EndDate", list_date="LISTINGDATE",
               state="LISTINGSTATE")
INDUSTRY = dict(code="Symbol", end="EndDate", ind_code="IndustryCode")

CONSOLIDATED = "A"
DROP_INDUSTRY_L1 = ["J"]          # financials
MIN_MONTHS_LISTED = 6
STATUTORY_LAG_MONTHS = 4          # annual report available end of April next year
