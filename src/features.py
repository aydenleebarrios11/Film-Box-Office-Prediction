import pandas as pd 
import numpy as np

MAJOR_STUDIOS = {
    "Walt Disney Pictures", "Warner Bros.", "Universal Pictures",
    "Paramount Pictures", "Sony Pictures", "20th Century Fox",
    "Columbia Pictures", "New Line Cinema", "DreamWorks",
}

STAR_WINDOW_YEARS = 9
STAR_TOP_N_FILMS = 5

def add_genre_dummies(df: pd.DataFrame) -> pd.DataFrame:
    genres = df["genres"].str.get_dummies(sep="|")
    return pd.concat([df, genres], axis=1)

def add_release_window(df: pd.DataFrame) -> pd.DataFrame:
    # LEAKAGE-SAFE: all derived from release_date, known before release
    df = df.copy()
    m = df["release_date"].dt.month
    d = df["release_date"].dt.day

    df["release_week"] = df["release_date"].dt.isocalendar().week.astype(int)
    df["opens_on_friday"] = (df["release_dow"] == 4).astype(int)
    df["is_memorial_day"] = ((m == 5) & (d >= 22)).astype(int)
    df["is_july4"] = ((m == 7) & (d <= 10)).astype(int)
    df["is_labor_day"] = ((m == 9) & (d <= 10)).astype(int)
    df["is_halloween"] = ((m == 10) & (d >= 24)).astype(int)
    df["is_thanksgiving"] = ((m == 11) & (d >= 18)).astype(int)
    df["is_christmas"] = ((m == 12) & (d >= 18)).astype(int)
    return df

def add_studio_tier(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["is_major_studio"] = df["production_companies"].apply(
        lambda x: int(any(studio in str(x) for studio in MAJOR_STUDIOS))
    )
    return df

def add_star_power(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["actor_star_power"] = _compute_person_power(df, "cast_ids")
    df["director_star_power"] = _compute_person_power(df, "director_ids")
    return df

# For each person ID in the cast/crew, 
# we find every film in prior_films they appeared in, 
# take their top STAR_TOP_N_FILMS by revenue, 
# and take the median revenue of those. That's their "star power score" for this film.

def _compute_person_power(df: pd.DataFrame, id_col: str) -> pd.Series:
    scores = []
    df_sorted = df.sort_values("release_date").reset_index(drop=True)

    for _, row in df_sorted.iterrows():
        person_ids = str(row[id_col]).split("|")
        cutoff_date = row["release_date"]
        cutoff_year = cutoff_date.year - STAR_WINDOW_YEARS

        prior_films = df_sorted[
            (df_sorted["release_date"] < cutoff_date) &
            (df_sorted["release_year"] >= cutoff_year)
        ]

        person_revenues = []
        for pid in person_ids:
            if not pid or pid == "nan":
                continue
            appeared_in = prior_films[
                prior_films[id_col].str.contains(pid, na=False)
            ]
            top_films = appeared_in.nlargest(STAR_TOP_N_FILMS, "revenue")
            if not top_films.empty:
                person_revenues.append(top_films["revenue"].median())

        scores.append(np.median(person_revenues) if person_revenues else 0.0)

    original_order_index = df.sort_values("release_date").index
    return pd.Series(scores, index=original_order_index).reindex(df.index)

MPAA_ORDER = {"G": 1, "PG": 2, "PG-13": 3, "R": 4, "NC-17": 5}

def add_mpaa_encoded(df: pd.DataFrame) -> pd.DataFrame:
    # LEAKAGE-SAFE: rating is assigned before release
    df = df.copy()
    df["mpaa_encoded"] = df["mpaa_rating"].map(MPAA_ORDER).fillna(3).astype(int)
    return df

def add_competition(df: pd.DataFrame) -> pd.DataFrame:
    # LEAKAGE-SAFE: competing films' release dates are publicly announced before release
    df = df.copy()
    dates = df["release_date"].values
    counts = []
    for row_date in dates:
        delta = np.abs((dates - row_date).astype("timedelta64[D]").astype(int))
        counts.append(int((delta <= 3).sum() - 1))  # exclude the film itself
    df["opening_competition"] = counts
    return df

def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = add_genre_dummies(df)
    df = add_release_window(df)
    df = add_studio_tier(df)
    df = add_star_power(df)
    df = add_mpaa_encoded(df)
    df = add_competition(df)
    return df

if __name__ == "__main__":
    from src.clean import load_raw, clean
    df = load_raw()
    df = clean(df)
    df = build_features(df)
    print(df.shape)
    print(df[["actor_star_power", "director_star_power", "is_major_studio"]].describe())
    
        


