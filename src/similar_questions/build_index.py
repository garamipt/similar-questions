"""Build a small or full FAISS search index from the prepared dataset."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import faiss
import numpy as np
import polars as pl

from similar_questions.paths import DATA_DIR, DATASET_FILE
from similar_questions.search import (
    TOP_K,
    Encoder,
    IndexMetadata,
    encode_titles,
    load_encoder,
    normalize_title,
)


def build_index(
    dataset: Path,
    output: Path,
    *,
    size: int = 1_000,
    seed: int = 42,
    device: str = "cpu",
    batch_size: int = 256,
    encoder: Encoder | None = None,
) -> IndexMetadata:
    """Publish complete artifacts to a new directory, without overwriting indexes."""
    if output.exists():
        raise FileExistsError(
            f"Output already exists: {output}; choose a new directory"
        )
    if size < TOP_K:
        raise ValueError(f"Index size must be at least {TOP_K}")
    if batch_size < 1:
        raise ValueError("Batch size must be positive")
    catalog = (
        pl.read_parquet(dataset)
        .filter(pl.col("in_index"))
        .select(pl.col("index").cast(pl.Int64), "title")
    )
    if size > catalog.height:
        raise ValueError(
            f"Requested {size} titles, but catalog contains {catalog.height}"
        )
    catalog = catalog.sample(n=size, seed=seed)
    if catalog["index"].null_count() or catalog["index"].n_unique() != size:
        raise ValueError("Catalog IDs must be unique and non-null")
    if (catalog["index"] < 0).any():
        raise ValueError("Catalog IDs must be non-negative")
    catalog = catalog.with_columns(
        pl.Series("title", [normalize_title(title) for title in catalog["title"]])
    )
    encoder = encoder if encoder is not None else load_encoder(device)
    faiss.omp_set_num_threads(1)
    index = None
    # Group similarly sized titles to reduce padding in the encoder.
    for batch in catalog.sort(pl.col("title").str.len_chars()).iter_slices(
        n_rows=batch_size
    ):
        vectors = encode_titles(encoder, batch["title"].to_list())
        if index is None:
            index = faiss.IndexIDMap(faiss.IndexFlatIP(vectors.shape[1]))
        index.add_with_ids(vectors, batch["index"].to_numpy())
        if index.ntotal % (batch_size * 20) == 0:
            print(f"Indexed {index.ntotal}/{size}", flush=True)
    if index is None or index.ntotal != size:
        raise ValueError("Index size does not match the selected catalog")
    unique_ids = np.unique(faiss.vector_to_array(index.id_map)).size
    if unique_ids != size:
        raise ValueError("FAISS IDs must be unique")
    metadata = IndexMetadata(
        count=index.ntotal, dimension=index.d, max_seq_length=encoder.max_seq_length
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".search-index-", dir=output.parent) as staging:
        directory = Path(staging) / "artifacts"
        directory.mkdir()
        faiss.write_index(index, str(directory / "index.faiss"))
        catalog.write_parquet(directory / "catalog.parquet")
        metadata.save(directory)
        directory.rename(output)
    return metadata


def main() -> None:
    """Build the 1k prototype by default; use --size 100000 for the full catalog."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET_FILE)
    parser.add_argument("--output", type=Path, default=DATA_DIR / "search-index")
    parser.add_argument("--size", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    start = perf_counter()
    metadata = build_index(
        args.dataset,
        args.output,
        size=args.size,
        seed=args.seed,
        device=args.device,
        batch_size=args.batch_size,
    )
    print(f"Vectors: {metadata.count}")
    print(f"Embedding dimension: {metadata.dimension}")
    print(f"Unique IDs: {metadata.count}")
    print(f"Index size: {(args.output / 'index.faiss').stat().st_size} bytes")
    print(f"Saved to {args.output} in {perf_counter() - start:.1f} s")


if __name__ == "__main__":
    main()
