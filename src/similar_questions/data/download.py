"""Download Stack Exchange title pairs and extract unique titles.

Run as ``uv run download-data``.
"""

import polars as pl

from similar_questions.paths import DATA_DIR, PAIRS_FILE, UNIQUE_TITLES_FILE

REPOSITORY = "sentence-transformers/stackexchange-duplicates"
REVISION = "fc97eea9fec060d8e9093227b62e76ccd09809cb"
DATASET_PATH = "title-title-pair/train-00000-of-00001.parquet"

DATASET_LINK = f"hf://datasets/{REPOSITORY}@{REVISION}/{DATASET_PATH}"


def download_data(dataset_link: str = DATASET_LINK) -> None:
    """Download title pairs from Hugging Face and normalize them.

    Titles are stripped and lowercased. The result is written to ``PAIRS_FILE``.

    Args:
        dataset_link: ``hf://`` URL of the parquet file, pinned to a revision.
    """
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    dataset_df = pl.read_parquet(dataset_link)

    dataset_df = dataset_df.with_columns(
        pl.col("title1").str.strip_chars().str.to_lowercase().alias("title1"),
        pl.col("title2").str.strip_chars().str.to_lowercase().alias("title2"),
    )

    dataset_df.write_parquet(PAIRS_FILE)


def find_unique_titles() -> None:
    """Collect unique titles from both columns of ``PAIRS_FILE``.

    Row order is arbitrary: titles are sorted later, in ``catalog``.
    The result is written to ``UNIQUE_TITLES_FILE``.
    """
    dataset_df = pl.read_parquet(PAIRS_FILE)

    unique_titles = (
        pl.concat([dataset_df.get_column("title1"), dataset_df.get_column("title2")])
        .unique()
        .alias("title")
        .to_frame()
    )

    unique_titles.write_parquet(UNIQUE_TITLES_FILE)


def main() -> None:
    """Download the pairs and build the unique titles file."""
    download_data()
    find_unique_titles()


if __name__ == "__main__":
    main()
