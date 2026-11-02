"""
Measure the Wikipedia coverage of entities to assign coverage tiers.

For each entity, the script fetches the monthly page views of its English
Wikipedia page (user traffic only, without bots) from June 2025 to May
2026 and takes the average, as in PopQA. The average decides the tier,
with thresholds set per dataset so that each tier received its quota:

    cities:   head >= 100k, mid >= 50k, tail < 50k
    athletes: head >= 30k,  mid >= 2k,  tail < 2k

Phones were tiered by their GSMArena hit count instead, so the products
entry is only a placeholder. The output column difficulty_tier holds the
coverage tier, not the attribute difficulty.

Input:  --input    Excel file with the entities
        --col      column with the Wikipedia page titles
        --dataset  cities | athletes | products
Output: <output>.csv   one row per entity: average, total, months found,
                       tier and the monthly counts
        <output>.json  the same records
Both are written to the working directory (prefix --output, default
"pageviews").

Usage:
    python scripts/data_construction/wiki_pageviews.py --input cities.xlsx --col "City" --dataset cities
    python scripts/data_construction/wiki_pageviews.py --input athletes.xlsx --col "Athlete" --dataset athletes
"""

import argparse
import json
import time

import requests
import pandas as pd

# ── Fixed date window ─────────────────────────────────────────────────────────
# Both start and end are inclusive (the API includes the month of the end date).
START = "20250601"   # June 2025
END   = "20260501"   # May 2026 (inclusive — API returns this month too)
EXPECTED_MONTHS = 12

# ── Dataset-specific coverage thresholds ──────────────────────────────────────
# Each entry: (label, minimum average, inclusive), from highest to lowest.
# The first minimum the average reaches wins. Products are not tiered by page
# views (see module docstring), so their entry is a placeholder.
THRESHOLDS: dict[str, list[tuple[str, float]]] = {
    "cities": [
        ("head", 100_000),
        ("mid",   50_000),
        ("tail",       0),
    ],
    "athletes": [
        ("head", 30_000),
        ("mid",   2_000),
        ("tail",      0),
    ],
    "products": [
        ("head", 999_999_999),   # placeholder — nothing will be head until updated
        ("mid",           0),
        ("tail",          0),
    ],
}

HEADERS = {
    "User-Agent": "WebToTable/1.0 (research project)"
}
PAGEVIEWS_API = (
    "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article"
    "/en.wikipedia/all-access/user/{title}/monthly/{start}/{end}"
)
SLEEP = 0.5


# ── Tier classifier ───────────────────────────────────────────────────────────

def classify(avg: float | None, dataset: str) -> str:
    """Return the coverage tier (head/mid/tail) for an average, or
    "unknown" if there is no data. An unknown dataset uses the product
    entry."""
    if avg is None:
        return "unknown"
    tiers = THRESHOLDS.get(dataset, THRESHOLDS["products"])
    for label, minimum in tiers:
        if avg >= minimum:
            return label
    return tiers[-1][0]   # fallback to last label


# ── API call ──────────────────────────────────────────────────────────────────

def fetch_pageviews(page_title: str) -> dict:
    """Fetch the monthly user page views of one English Wikipedia page over
    the fixed window. Returns {"YYYY-MM": views}, or {} if the page is
    missing or the request fails."""
    title = page_title.strip().replace(" ", "_")
    url   = PAGEVIEWS_API.format(title=title, start=START, end=END)
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code == 404:
            print(f"  [pageviews] 404 — page not found: '{title}'")
            return {}
        resp.raise_for_status()
        items = resp.json().get("items", [])
        # The API timestamp is "YYYYMMDDHH" (e.g. "2025060100"), reformatted to "YYYY-MM".
        result = {}
        for item in items:
            ts = item["timestamp"]          # e.g. "2025060100"
            year, month = ts[:4], ts[4:6]
            result[f"{year}-{month}"] = item["views"]
        return result
    except Exception as e:
        print(f"  [pageviews] Error for '{title}': {e}")
        return {}


# ── xlsx loader ───────────────────────────────────────────────────────────────

def load_entities(path: str, col: str, sheet=None) -> list[str]:
    """Read the page titles from one column of an Excel sheet.

    Raises:
        ValueError: If the column does not exist.
    """
    df = pd.read_excel(path, sheet_name=sheet or 0, dtype=str)
    df.columns = df.columns.str.strip()
    if col not in df.columns:
        raise ValueError(f"Column '{col}' not found. Available: {list(df.columns)}")
    entities = df[col].dropna().str.strip().tolist()
    print(f"Loaded {len(entities)} entities from '{path}' (column: '{col}')")
    return entities


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    """Fetch the page views of all entities, tier them, and write the CSV
    and JSON files."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--input",   required=True,
                        help="Path to .xlsx file")
    parser.add_argument("--col",     required=True,
                        help="Column with Wikipedia page titles")
    parser.add_argument("--dataset", required=True,
                        choices=["cities", "athletes", "products"],
                        help="Dataset type — determines head/mid/tail thresholds")
    parser.add_argument("--sheet",   default=None,
                        help="Sheet name or index (default: first)")
    parser.add_argument("--output",  default="pageviews",
                        help="Output file prefix (no extension)")
    args = parser.parse_args()

    print(f"Date window: {START[:4]}-{START[4:6]} to {END[:4]}-{END[4:6]} "
          f"({EXPECTED_MONTHS} months, fixed, user traffic only)")
    thresholds_display = ", ".join(
        f"{label} ≥ {mn:,}" for label, mn in THRESHOLDS[args.dataset] if mn > 0
    )
    print(f"Thresholds ({args.dataset}): {thresholds_display}\n")

    entities = load_entities(args.input, args.col, args.sheet)

    records = []
    for name in entities:
        print(f"→ {name}")
        monthly = fetch_pageviews(name)
        time.sleep(SLEEP)

        counts   = list(monthly.values())
        avg      = round(sum(counts) / len(counts), 1) if counts else None
        total    = sum(counts) if counts else None
        n_months = len(counts)
        tier     = classify(avg, args.dataset)

        if n_months > 0 and n_months < EXPECTED_MONTHS:
            print(f" only {n_months}/{EXPECTED_MONTHS} months returned — check page title")

        record = {
            "entity":            name,
            "avg_monthly_views": avg,
            "total_views":       total,
            "months_found":      n_months,
            "difficulty_tier":   tier,
            **{f"views_{k}": v for k, v in sorted(monthly.items())},
        }
        records.append(record)

        if avg is not None:
            print(f"  avg={avg:,.0f}/month | {n_months} months | tier={tier.upper()}")
        else:
            print(f"  no data")

    # ── Output ────────────────────────────────────────────────────────────────
    df = pd.DataFrame(records)
    df = df.sort_values("avg_monthly_views", ascending=False, na_position="last")

    df.to_csv(f"{args.output}.csv", index=False)
    with open(f"{args.output}.json", "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False, default=str)

    print(f"\n Saved {args.output}.csv and {args.output}.json")
    print("\nSummary (sorted by avg monthly views):")
    summary_cols = ["entity", "avg_monthly_views", "months_found", "difficulty_tier"]
    print(df[[c for c in summary_cols if c in df.columns]].to_string(index=False))

    # Tier breakdown
    print("\nTier breakdown:")
    print(df["difficulty_tier"].value_counts().to_string())


if __name__ == "__main__":
    main()