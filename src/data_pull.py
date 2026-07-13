import os
import time
import requests
import pandas as pd 
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

TMDB_API_KEY = os.getenv("TMDB_API_KEY")
BASE_URL = "https://api.themoviedb.org/3"
RAW_DIR = Path(__file__).parent.parent / "data" / "raw"


def _get(endpoint :str, params :dict = None) -> dict:
    params = params or {}
    params["api_key"] = TMDB_API_KEY
    response = requests.get(f"{BASE_URL}{endpoint}", params=params, timeout=10)
    response.raise_for_status()
    return response.json()


# Retrieve top-grossing movies from TMDB discover endpoint, sorted by revenue, with a minimum release year filter
def fetch_discover_page(page: int, min_year: int = 1980) -> list[dict]:
    data = _get("/discover/movie", {
        "sort_by": "revenue.desc",
        "primary_release_date.gte": f"{min_year}-01-01",
        "with_original_language": "en",
        "page": page,
    })
    return data.get("results", [])


# Retrieve detailed information for a specific movie, including release dates and credits (cast and crew)
def fetch_movie_details(movie_id: int) -> dict:
    return _get(f"/movie/{movie_id}", {"append_to_response": "release_dates,credits"})


# Extract the US MPAA rating from the release dates information
def pull_dataset(n_pages: int = 250, sleep: float = 0.25) -> pd.DataFrame:
    if not TMDB_API_KEY:
        raise EnvironmentError("Set TMDB_API_KEY in .env before running the data pull")

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print(f"Starting data pull for {n_pages} pages of top-grossing movies...")
    movie_ids = []
    for page in range(1, n_pages + 1):
        results = fetch_discover_page(page)
        if not results:
            break
        movie_ids.extend(r["id"] for r in results)
        if page % 50 == 0:
            print(f"  page {page}/{n_pages} — {len(movie_ids)} ids so far")
        time.sleep(sleep)
    
    movie_ids = list(dict.fromkeys(movie_ids))
    print(f"Fetching details for {len(movie_ids)} films...")

    records = []
    for i, mid in enumerate(movie_ids):
        try:
            detail = fetch_movie_details(mid)
            records.append(_flatten(detail))
        except Exception as e:
            print(f"  skipping {mid}: {e}")
        if (i + 1) % 200 == 0:
            print(f"  {i + 1}/{len(movie_ids)} done")
        time.sleep(sleep)

    df = pd.DataFrame(records)
    out_path = RAW_DIR / "tmdb_raw.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    return df

# Formats the detailed movie information into a flat structure for CSV output
def _flatten(detail: dict) -> dict:
    # Top 5 billed cast by order
    cast = detail.get("credits", {}).get("cast", [])
    cast_sorted = sorted(cast, key=lambda x: x.get("order", 99))
    actor_ids = [c["id"] for c in cast_sorted[:5]]

    # Director
    crew = detail.get("credits", {}).get("crew", [])
    director_ids = [c["id"] for c in crew if c.get("job") == "Director"]

    # US MPAA rating
    mpaa = _extract_mpaa(detail.get("release_dates", {}).get("results", []))

    return {
        "tmdb_id": detail.get("id"),
        "title": detail.get("title"),
        "release_date": detail.get("release_date"),
        "budget": detail.get("budget"),
        "revenue": detail.get("revenue"),
        "runtime": detail.get("runtime"),
        "genres": "|".join(g["name"] for g in detail.get("genres", [])),
        "production_companies": "|".join(c["name"] for c in detail.get("production_companies", [])),
        "belongs_to_collection": bool(detail.get("belongs_to_collection")),
        "collection_name": (detail.get("belongs_to_collection") or {}).get("name"),
        "original_language": detail.get("original_language"),
        "cast_ids": "|".join(str(a) for a in actor_ids),
        "director_ids": "|".join(str(d) for d in director_ids),
        "mpaa_rating": mpaa,
        "_banned_popularity": detail.get("popularity"),
        "_banned_vote_count": detail.get("vote_count"),
        "_banned_vote_average": detail.get("vote_average"),
    }

def _extract_mpaa(release_results: list) -> str:
    for country in release_results:
        if country.get("iso_3166_1") == "US":
            for rel in country.get("release_dates", []):
                cert = rel.get("certification", "").strip()
                if cert:
                    return cert
    return ""

if __name__ == "__main__":
    pull_dataset()