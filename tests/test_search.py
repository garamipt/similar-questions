"""Fast checks using real FAISS without downloading encoder weights."""

import json
from io import BytesIO
from pathlib import Path
from urllib.request import Request

import numpy as np
import polars as pl
import pytest

from similar_questions.build_index import build_index
from similar_questions.client import find_neighbor_ids
from similar_questions.search import (
    TOP_K,
    FloatMatrix,
    IndexMetadata,
    encode_titles,
    load_catalog,
    load_index,
)


class TestEncoder:
    max_seq_length = 32

    def encode(self, sentences: list[str], **kwargs: object) -> FloatMatrix:
        assert kwargs["prompt"] == ""
        assert kwargs["normalize_embeddings"]
        assert len(sentences) <= 2
        return np.array([[3, int(title)] for title in sentences], dtype=np.float32)


@pytest.fixture
def artifacts(tmp_path: Path) -> Path:
    dataset = tmp_path / "dataset.parquet"
    pl.DataFrame(
        {
            "index": [90, 2, 17, 81, 24, 66],
            "title": [" 100 ", "2", "3", "4", "5", "6"],
            "in_index": [True] * 5 + [False],
        }
    ).write_parquet(dataset)
    output = tmp_path / "index"
    build_index(dataset, output, size=TOP_K, batch_size=2, encoder=TestEncoder())
    return output


def test_round_trip(artifacts: Path) -> None:
    metadata = IndexMetadata.load(artifacts)
    assert (metadata.count, metadata.dimension) == (5, 2)
    catalog = load_catalog(artifacts, metadata)
    assert catalog[90] == "100"
    assert 66 not in catalog
    index = load_index(artifacts)
    matrix = encode_titles(TestEncoder(), [" 100 ", "2"])
    np.testing.assert_allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-6)
    scores, ids = index.search(matrix, TOP_K)
    assert ids[:, 0].tolist() == [90, 2]
    assert set(ids[0]) == catalog.keys()
    assert (np.diff(scores, axis=1) <= 0).all()


def test_wrong_ids(artifacts: Path) -> None:
    path = artifacts / "catalog.parquet"
    pl.read_parquet(path).with_columns(pl.col("index") + 1).write_parquet(path)
    with pytest.raises(ValueError, match="FAISS IDs"):
        load_index(artifacts)


def test_refuse_overwrite(artifacts: Path) -> None:
    with pytest.raises(FileExistsError):
        build_index(artifacts.parent / "dataset.parquet", artifacts)


@pytest.mark.parametrize("title", ["", "  ", "\n"])
def test_empty_title(title: str) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        encode_titles(TestEncoder(), [title])


@pytest.mark.parametrize("invalid", [False, True])
def test_http_contract(monkeypatch: pytest.MonkeyPatch, invalid: bool) -> None:
    ids = [42, 7, 33, 2, 12]

    def respond(request: Request, timeout: float) -> BytesIO:
        assert request.full_url.endswith("/v2/models/similar_questions/infer")
        assert json.loads(request.data) == {
            "inputs": [
                {
                    "name": "EMBEDDING",
                    "datatype": "FP32",
                    "shape": [2],
                    "data": [1.0, 0.0],
                }
            ],
            "outputs": [{"name": "NEIGHBOR_IDS"}],
        }
        output = {
            "name": "NEIGHBOR_IDS",
            "shape": [5],
            "datatype": "INT32" if invalid else "INT64",
            "data": ids,
        }
        return BytesIO(json.dumps({"outputs": [output]}).encode())

    monkeypatch.setattr("similar_questions.client.urlopen", respond)
    vector = np.array([1, 0], dtype=np.float32)
    if invalid:
        with pytest.raises(ValueError, match="INT64"):
            find_neighbor_ids(vector)
    else:
        assert find_neighbor_ids(vector) == ids
