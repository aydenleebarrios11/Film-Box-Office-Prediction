import pandas as pd
import numpy as np
from pathlib import Path

RAW_DIR = Path(__file__).parent.parent / "data" / "raw"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"

BANNED_COLUMNS = ["_banned_popularity", "_banned_vote_count", "_banned_vote_average"]
MIN_REVENUE = 10_000
MIN_RUNTIME = 40

INFLATION_BASE_YEAR = 2023
# BLS CPI annual averages (all urban consumers, 1982-84=100)
CPI_BY_YEAR = {
    1980: 82.4,  1981: 90.9,  1982: 96.5,  1983: 99.6,  1984: 103.9,
    1985: 107.6, 1986: 109.6, 1987: 113.6, 1988: 118.3, 1989: 124.0,
    1990: 130.7, 1991: 136.2, 1992: 140.3, 1993: 144.5, 1994: 148.2,
    1995: 152.4, 1996: 156.9, 1997: 160.5, 1998: 163.0, 1999: 166.6,
    2000: 172.2, 2001: 177.1, 2002: 179.9, 2003: 184.0, 2004: 188.9,
    2005: 195.3, 2006: 201.6, 2007: 207.3, 2008: 215.3, 2009: 214.5,
    2010: 218.1, 2011: 224.9, 2012: 229.6, 2013: 233.0, 2014: 236.7,
    2015: 237.0, 2016: 240.0, 2017: 245.1, 2018: 251.1, 2019: 255.7,
    2020: 258.8, 2021: 270.9, 2022: 292.7, 2023: 304.7, 2024: 314.1,
}

def _adjust_for_inflation(df: pd.DataFrame) -> pd.DataFrame:
    base_cpi = CPI_BY_YEAR[INFLATION_BASE_YEAR]
    df["cpi_factor"] = df["release_year"].map(CPI_BY_YEAR).fillna(base_cpi)
    df["revenue"] = df["revenue"] * (base_cpi / df["cpi_factor"])
    df["budget"] = df["budget"] * (base_cpi / df["cpi_factor"])
    df = df.drop(columns=["cpi_factor"])
    return df

def load_raw() -> pd.DataFrame:
    path = RAW_DIR / "tmdb_raw.csv"
    df = pd.read_csv(path, parse_dates=["release_date"])
    return df

def _handle_budget(df: pd.DataFrame) -> pd.DataFrame:
    # TMDB stores missing budget as 0
    df["budget"] = df["budget"].replace(0, np.nan)

    # flag which rows have no budget
    df["budget_known"] = df["budget"].notna().astype(int)

    # fill missing budgets with the median budget for that genre + decade
    df["decade"] = (df["release_year"] // 10) * 10
    genre_decade_median = (
        df[df["budget_known"] == 1]
        .groupby(["genres", "decade"])["budget"]
        .median()
    )
    df["budget"] = df.apply(
        lambda row: genre_decade_median.get(
            (row["genres"], row["decade"]), df["budget"].median()
        ) if pd.isna(row["budget"]) else row["budget"],
        axis=1,
    )
    df = df.drop(columns=["decade"])
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    # No banned columns
    df = df.drop(columns=BANNED_COLUMNS, errors="ignore")

    # Drop rows with no release date
    df = df.dropna(subset=["release_date"])

    # Filter by minimum revenue
    df = df[df["revenue"] >= MIN_REVENUE].copy()

    # Filter by minimum runtime
    df = df[df["runtime"] >= MIN_RUNTIME].copy()

    # release date features
    df["release_year"] = df["release_date"].dt.year
    df["release_month"] = df["release_date"].dt.month
    df["release_dow"] = df["release_date"].dt.dayofweek  # 0=Monday, 4=Friday

    # handle missing budget
    df = _handle_budget(df)

    # inflate all dollar values to 2023 dollars before modeling
    df = _adjust_for_inflation(df)

    # log-transform the target
    df["log_revenue"] = np.log1p(df["revenue"])

    return df


def assert_no_leakage(df: pd.DataFrame) -> None:
    leaky = [c for c in df.columns if c.startswith("_banned_")]
    assert not leaky, f"Leaky columns in DataFrame: {leaky}"


def save_processed(df: pd.DataFrame, filename: str = "tmdb_clean.csv") -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    path = PROCESSED_DIR / filename
    df.to_csv(path, index=False)
    print(f"Saved {len(df)} rows to {path}")

if __name__ == "__main__":
    df = load_raw()
    df = clean(df)
    assert_no_leakage(df)
    save_processed(df)
    print(df.shape)
    print(df.dtypes)
