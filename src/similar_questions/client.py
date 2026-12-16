"""Encode questions locally and send one FP32 vector per Triton request."""

import argparse
import json
import os
import sys
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np
from numpy.typing import NDArray

from similar_questions.paths import DATA_DIR
from similar_questions.search import (
    TOP_K,
    IndexMetadata,
    encode_titles,
    load_catalog,
    load_encoder,
    load_index,
)

DEFAULT_URL = "http://localhost:8000"


def find_neighbor_ids(
    embedding: NDArray[np.float32], *, url: str = DEFAULT_URL, timeout: float = 30
) -> list[int]:
    """Send an embedding to Triton and return five IDs in nearest-first order.

    Args:
        embedding: One normalized FP32 query vector.
        url: Base URL of the Triton HTTP server.
        timeout: Network timeout in seconds.

    Raises:
        HTTPError: If Triton rejects the request, e.g. for an incorrect dimension.
        ValueError: If the response violates the search contract.
    """
    payload = {
        "inputs": [
            {
                "name": "EMBEDDING",
                "shape": list(embedding.shape),
                "datatype": "FP32",
                "data": embedding.tolist(),
            }
        ],
        "outputs": [{"name": "NEIGHBOR_IDS"}],
    }
    request = Request(
        url.rstrip("/") + "/v2/models/similar_questions/infer",
        data=json.dumps(payload, allow_nan=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=timeout) as response:
        outputs = json.load(response)["outputs"]
    if len(outputs) != 1:
        raise ValueError("Expected one output tensor")
    output = outputs[0]
    ids = output["data"]
    if (
        output["name"] != "NEIGHBOR_IDS"
        or output["datatype"] != "INT64"
        or output["shape"] != [TOP_K]
        or len(ids) != TOP_K
        or any(type(node) is not int or node < 0 for node in ids)
        or len(set(ids)) != TOP_K
    ):
        raise ValueError(f"Expected {TOP_K} distinct non-negative INT64 IDs")
    return ids


def main() -> None:
    """Resolve server IDs locally and optionally compare them with local FAISS."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="+")
    parser.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--artifacts",
        type=Path,
        default=os.getenv("SEARCH_INDEX_DIR", DATA_DIR / "search-index"),
    )
    parser.add_argument("--check-local", action="store_true")
    args = parser.parse_args()
    try:
        metadata = IndexMetadata.load(args.artifacts)
        titles = load_catalog(args.artifacts, metadata)
        encoder = load_encoder(args.device)
        encoder.max_seq_length = metadata.max_seq_length
        vectors = encode_titles(encoder, args.queries)
        index = load_index(args.artifacts) if args.check_local else None
        results = []
        for query, vector in zip(args.queries, vectors, strict=True):
            ids = find_neighbor_ids(vector, url=args.url, timeout=args.timeout)
            if not all(node in titles for node in ids):
                raise ValueError("Triton returned an ID outside the local catalog")
            if index is not None:
                _, local_ids = index.search(vector[None, :], TOP_K)
                if ids != local_ids[0].tolist():
                    raise ValueError("Triton results differ from local search")
            neighbors = [{"id": node, "title": titles[node]} for node in ids]
            results.append({"query": query, "neighbors": neighbors})
    except HTTPError as error:
        parser.exit(1, f"HTTP {error.code}: {error.read().decode(errors='replace')}\n")
    except (OSError, URLError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    if args.check_local:
        print("Triton results match local search", file=sys.stderr)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
