"""Run explicitly against a live Triton instance and the full catalog."""

import os
from pathlib import Path
from urllib.error import HTTPError

import polars as pl
import pytest

from similar_questions.client import find_neighbor_ids
from similar_questions.paths import DATA_DIR, DATASET_FILE, PAIRS_FILE
from similar_questions.search import (
    TOP_K,
    Encoder,
    IndexMetadata,
    encode_titles,
    load_catalog,
    load_encoder,
    load_index,
)

ARTIFACTS = Path(os.getenv("SEARCH_INDEX_DIR", DATA_DIR / "search-index-100k"))
CASES_FILE = Path(__file__).with_name("queries.csv")


@pytest.fixture(scope="module")
def dataset() -> pl.DataFrame:
    return pl.read_parquet(DATASET_FILE)


@pytest.fixture(scope="module")
def catalog(dataset: pl.DataFrame) -> dict[int, str]:
    metadata = IndexMetadata.load(ARTIFACTS)
    assert (metadata.count, metadata.dimension) == (100_000, 1024)
    titles = load_catalog(ARTIFACTS, metadata)
    indexed = dataset.filter(pl.col("in_index")).select("index", "title")
    assert titles == dict(indexed.iter_rows())
    assert len(set(titles.values())) == metadata.count
    return titles


@pytest.fixture(scope="module")
def encoder() -> Encoder:
    model = load_encoder(os.getenv("ENCODER_DEVICE", "cpu"))
    model.max_seq_length = IndexMetadata.load(ARTIFACTS).max_seq_length
    return model


def test_known_questions(catalog: dict[int, str], encoder: Encoder) -> None:
    # Take ten evenly spaced original IDs, independent of FAISS insertion order.
    known = sorted(catalog)[::10_000]
    vectors = encode_titles(encoder, [catalog[node] for node in known])
    for node, vector in zip(known, vectors, strict=True):
        ids = find_neighbor_ids(vector)
        assert set(ids) <= catalog.keys()
        assert ids[0] == node, (node, ids)
    print(f"Self retrieval at rank 1: {len(known)}/{len(known)}")


def test_invalid_dimension_and_recovery(
    catalog: dict[int, str], encoder: Encoder
) -> None:
    vectors = encode_titles(encoder, [catalog[min(catalog)]])
    _, local = load_index(ARTIFACTS).search(vectors, TOP_K)
    assert find_neighbor_ids(vectors[0]) == local[0].tolist()
    with pytest.raises(HTTPError) as rejected:
        find_neighbor_ids(vectors[0, :-1])
    assert rejected.value.code == 400
    assert find_neighbor_ids(vectors[0]) == local[0].tolist()


def test_duplicate_hit_at_five(
    dataset: pl.DataFrame, catalog: dict[int, str], encoder: Encoder
) -> None:
    cases = pl.read_csv(CASES_FILE)
    assert cases["query_id"].n_unique() == cases.height >= 10
    queries = dataset.filter(pl.col("index").is_in(cases["query_id"].to_list()))
    assert not queries["in_index"].any()
    assert queries["label"].n_unique() == cases.height
    by_id = dict(queries.select("index", "title").iter_rows())
    texts = [by_id[node] for node in cases["query_id"]]
    expected = [catalog[node] for node in cases["expected_id"]]
    assert set(texts).isdisjoint(catalog.values())
    pairs = pl.DataFrame({"title1": texts, "title2": expected})
    source = pl.read_parquet(PAIRS_FILE)
    assert pairs.join(source, on=["title1", "title2"], how="anti").is_empty()

    hits = 0
    vectors = encode_titles(encoder, texts)
    for (query, target), vector in zip(cases.iter_rows(), vectors, strict=True):
        ids = find_neighbor_ids(vector)
        assert set(ids) <= catalog.keys()
        hits += target in ids
        print(f"Query {query}, expected {target}, got {ids}")
    print(f"Hit@5: {hits}/{cases.height} = {hits / cases.height:.2%}")
