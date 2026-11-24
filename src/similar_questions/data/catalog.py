"""Build the duplicate graph and select the catalog for the search index.

Run as ``uv run build-catalog`` after ``uv run download-data``.
"""

import numpy as np
import polars as pl
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components

from similar_questions.paths import DATASET_FILE, PAIRS_FILE, UNIQUE_TITLES_FILE


def find_components() -> tuple[pl.DataFrame, np.ndarray]:
    """Find connected components of the duplicate graph.

    Nodes are unique titles sorted lexicographically, and the row number is
    the node ID. Edges are title pairs.

    Returns:
        Sorted unique titles with an ``index`` column (node ID), and an array
        of component labels aligned with its rows.

    Raises:
        ValueError: If a title from the pairs is missing in the unique titles.
    """
    df_pairs = pl.read_parquet(PAIRS_FILE)

    df_unique = pl.read_parquet(UNIQUE_TITLES_FILE)
    df_unique = df_unique.sort("title").with_row_index()

    df_pair_indexed = (
        df_pairs.join(
            df_unique, left_on="title1", right_on="title", how="left", validate="m:1"
        )
        .join(df_unique, left_on="title2", right_on="title", how="left", validate="m:1")
        .select(
            [
                pl.col("index").alias("index_title1"),
                pl.col("index_right").alias("index_title2"),
            ]
        )
    )
    if df_pair_indexed.get_column("index_title1").null_count() > 0:
        raise ValueError(
            "Null values found in index_title1. "
            + "This indicates that some titles in title1 "
            + "do not have corresponding entries in the unique titles dataset."
        )
    if df_pair_indexed.get_column("index_title2").null_count() > 0:
        raise ValueError(
            "Null values found in index_title2. "
            + "This indicates that some titles in title2 "
            + "do not have corresponding entries in the unique titles dataset."
        )

    adjacency = coo_array(
        (
            np.ones(len(df_pair_indexed)),
            (
                df_pair_indexed["index_title1"].to_numpy(),
                df_pair_indexed["index_title2"].to_numpy(),
            ),
        ),
        shape=(len(df_unique), len(df_unique)),
    )

    _, labels = connected_components(adjacency, directed=False, return_labels=True)

    return df_unique, labels


def split_dataset(
    df_unique: pl.DataFrame, index_size: int = 100_000, seed: int = 42
) -> np.ndarray:
    """Randomly select node IDs for the search index.

    Args:
        df_unique: Unique titles; only the number of rows is used.
        index_size: Number of titles to put in the index.
        seed: Seed for ``numpy.random.default_rng``.

    Returns:
        Array of ``index_size`` distinct node IDs.
    """
    rng = np.random.default_rng(seed)
    index_node_ids = rng.choice(
        np.arange(len(df_unique)), size=index_size, replace=False
    )
    return index_node_ids


def save_with_split_labels(
    df_unique: pl.DataFrame,
    labels: np.ndarray,
    index_node_ids: np.ndarray,
) -> None:
    """Write titles with component labels and the index flag to ``DATASET_FILE``.

    Output columns: ``index`` (node ID), ``title``, ``label`` (component ID),
    ``in_index`` (selected for the index).

    Args:
        df_unique: Sorted unique titles from ``find_components``.
        labels: Component label for each row of ``df_unique``.
        index_node_ids: Node IDs selected for the index.
    """
    df_unique.with_columns(
        [
            pl.Series("label", labels),
            pl.Series("in_index", np.isin(np.arange(len(df_unique)), index_node_ids)),
        ]
    ).write_parquet(DATASET_FILE)


def main() -> None:
    """Find components, select the catalog and save the result."""
    df_unique, labels = find_components()
    index_node_ids = split_dataset(df_unique)
    save_with_split_labels(df_unique, labels, index_node_ids)


if __name__ == "__main__":
    main()
