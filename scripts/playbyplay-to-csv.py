"""Write recent play-by-play from the Kaggle parquet file to CSV.

Keeps the 2024-25 and 2025-26 seasons and whatever has been played of the
current season. Recent games store their date on gameDateTimeEst_g, so
the two date columns are combined before the cutoff is applied.
"""

from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "data" / "raw" / "PlayByPlay.parquet"
DEST = ROOT / "data" / "raw" / "PlayByPlay.csv"

# Opening day of 2024-25. Later rows are that season, 2025-26, or the
# season in progress.
SEASON_START = "2024-10-01"


def recent_plays() -> pl.LazyFrame:
    frame = pl.scan_parquet(SOURCE)
    schema = frame.collect_schema()
    list_columns = [name for name, dtype in schema.items() if isinstance(dtype, pl.List)]
    # Filter on the stored date columns before any rewrite. The cutoff used to
    # depend on a coalesced column, so Polars decoded every season back to 1996
    # and held that table in memory.
    kept = frame.filter(
        (pl.col("gameDateTimeEst") >= SEASON_START) | (pl.col("gameDateTimeEst_g") >= SEASON_START)
    )
    return kept.with_columns(
        pl.coalesce(
            pl.col("gameDateTimeEst").cast(pl.Utf8),
            pl.col("gameDateTimeEst_g").cast(pl.Utf8),
        ).alias("gameDateTimeEst"),
        pl.coalesce(
            pl.col("gameType").cast(pl.Utf8),
            pl.col("gameType_g").cast(pl.Utf8),
        ).alias("gameType"),
        *[pl.col(name).list.join("|").alias(name) for name in list_columns],
    )


def main() -> None:
    plays = recent_plays()
    season = (
        pl.when(pl.col("gameDateTimeEst") >= "2026-10-01")
        .then(pl.lit("2026-27"))
        .when(pl.col("gameDateTimeEst") >= "2025-10-01")
        .then(pl.lit("2025-26"))
        .otherwise(pl.lit("2024-25"))
    )
    summary = (
        plays.group_by(season.alias("season"))
        .agg(pl.len().alias("rows"), pl.col("gameId").n_unique().alias("games"))
        .sort("season")
        .collect(engine="streaming")
    )
    DEST.parent.mkdir(parents=True, exist_ok=True)
    plays.sink_csv(DEST, engine="streaming", maintain_order=False)
    written = sum(summary["rows"].to_list())
    print(summary)
    print(f"Wrote {written:,} rows to {DEST}")


if __name__ == "__main__":
    main()
