"""Shared encoder, persisted FAISS artifacts and local nearest-neighbor search."""

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

import faiss
import numpy as np
import numpy.typing as npt
import polars as pl

MODEL_NAME = "Qwen/Qwen3-Embedding-0.6B"
MODEL_REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
TOP_K = 5
NORMALIZATION = "strip-lower"

type FloatMatrix = npt.NDArray[np.float32]


class Encoder(Protocol):
    """Interface used by the index builder and the search service."""

    max_seq_length: int

    def encode(self, sentences: list[str], **kwargs: object) -> FloatMatrix:
        """Encode titles into a matrix of vectors."""
        ...


def load_encoder(device: str = "cpu") -> Encoder:
    """Load the pinned encoder in float32 for both catalog and query inference."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(
        MODEL_NAME,
        revision=MODEL_REVISION,
        device=device,
        model_kwargs={"dtype": "float32"},
    )


def normalize_title(title: str) -> str:
    """Apply the same normalization to indexed titles and search queries."""
    if not isinstance(title, str) or not title.strip():
        raise ValueError("Queries and titles must be non-empty strings")
    return title.strip().lower()


def encode_titles(encoder: Encoder, titles: Sequence[str]) -> FloatMatrix:
    """Encode titles and normalize after conversion to FAISS's float32 format."""
    vectors = np.ascontiguousarray(
        encoder.encode(
            [normalize_title(title) for title in titles],
            normalize_embeddings=True,
            convert_to_numpy=True,
            prompt="",
        ),
        dtype=np.float32,
    )
    if vectors.ndim != 2 or vectors.shape[0] != len(titles) or vectors.shape[1] == 0:
        raise ValueError("Encoder returned an unexpected embedding shape")
    if not np.isfinite(vectors).all():
        raise ValueError("Encoder returned non-finite embeddings")
    # Reduced-precision normalization can drift from unit length. Casting to
    # float32 does not fix that drift, so normalize again in the shared path.
    # Accumulate squared lengths in float64 without copying the whole matrix.
    norms = np.sqrt(np.einsum("ij,ij->i", vectors, vectors, dtype=np.float64))
    if (norms == 0).any():
        raise ValueError("Encoder returned zero-length embeddings")
    vectors /= norms[:, np.newaxis]
    return vectors


@dataclass(frozen=True)
class IndexMetadata:
    """Encoder settings that must stay consistent when replacing an index."""

    count: int
    dimension: int
    max_seq_length: int
    model_name: str = MODEL_NAME
    model_revision: str = MODEL_REVISION
    normalization: str = NORMALIZATION
    schema_version: int = 1

    def save(self, directory: Path) -> None:
        """Write a readable manifest next to the index and catalog."""
        (directory / "manifest.json").write_text(
            json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, directory: Path) -> "IndexMetadata":
        """Reject artifacts built with a different encoder or preprocessing."""
        metadata = cls(
            **json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        )
        if (
            metadata.schema_version != 1
            or metadata.model_name != MODEL_NAME
            or metadata.model_revision != MODEL_REVISION
            or metadata.normalization != NORMALIZATION
            or metadata.count < TOP_K
            or metadata.dimension < 1
            or metadata.max_seq_length < 1
        ):
            raise ValueError("Unsupported or invalid index manifest; rebuild the index")
        return metadata


@dataclass(frozen=True)
class SearchResult:
    """Aligned result matrices, each shaped (number of queries, five)."""

    ids: npt.NDArray[np.int64]
    titles: npt.NDArray[np.object_]
    scores: FloatMatrix


class SearchEngine:
    """Load an encoder once and search a persisted cosine-similarity index."""

    def __init__(
        self, directory: Path, *, encoder: Encoder | None = None, device: str = "cpu"
    ) -> None:
        """Validate index/catalog alignment before accepting requests."""
        faiss.omp_set_num_threads(1)
        metadata = IndexMetadata.load(directory)
        self.index = faiss.read_index(str(directory / "index.faiss"))
        catalog = pl.read_parquet(directory / "catalog.parquet")
        if (
            self.index.ntotal != metadata.count
            or self.index.d != metadata.dimension
            or self.index.metric_type != faiss.METRIC_INNER_PRODUCT
            or not isinstance(self.index, faiss.IndexIDMap)
            or catalog.height != metadata.count
            or catalog.schema != {"index": pl.Int64, "title": pl.String}
            or catalog.null_count().sum_horizontal().item() != 0
            or catalog["index"].n_unique() != metadata.count
        ):
            raise ValueError("FAISS index and catalog do not match the manifest")
        index_ids = faiss.vector_to_array(self.index.id_map)
        if not np.array_equal(np.sort(index_ids), np.sort(catalog["index"].to_numpy())):
            raise ValueError("FAISS IDs do not match catalog IDs")
        self.titles_by_id = dict(catalog.iter_rows())
        self.encoder = encoder if encoder is not None else load_encoder(device)
        self.encoder.max_seq_length = metadata.max_seq_length

    def search(self, queries: Sequence[str]) -> SearchResult:
        """Return five neighbors per query in descending cosine similarity."""
        if not queries:
            raise ValueError("At least one query is required")
        vectors = encode_titles(self.encoder, queries)
        if vectors.shape[1] != self.index.d:
            raise ValueError("Query embedding dimension does not match the index")
        scores, ids = self.index.search(vectors, TOP_K)
        titles = np.array(
            [[self.titles_by_id[int(node_id)] for node_id in row] for row in ids],
            dtype=object,
        )
        return SearchResult(ids=ids, titles=titles, scores=scores)
