"""Query Triton over HTTP/JSON without requiring a Triton client library."""

import argparse
import json
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


@dataclass(frozen=True)
class Neighbor:
    """One title returned by the search service."""

    id: int
    title: str
    score: float


def query_triton(
    queries: Sequence[str],
    *,
    url: str = "http://localhost:8000",
    timeout: float = 120,
) -> list[list[Neighbor]]:
    """Send a vector of queries and decode Triton's three aligned outputs."""
    if not queries or any(not isinstance(q, str) or not q.strip() for q in queries):
        raise ValueError("Provide at least one non-empty query")
    payload = {
        "inputs": [
            {
                "name": "QUERY",
                "shape": [len(queries)],
                "datatype": "BYTES",
                "data": list(queries),
            }
        ],
        "outputs": [{"name": name} for name in ("IDS", "TITLES", "SCORES")],
    }
    request = Request(
        url.rstrip("/") + "/v2/models/similar_questions/infer",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        message = error.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Triton returned HTTP {error.code}: {message}") from error
    outputs = {output["name"]: output for output in result["outputs"]}
    for name in ("IDS", "TITLES", "SCORES"):
        if (
            outputs[name]["shape"] != [len(queries), 5]
            or len(outputs[name]["data"]) != len(queries) * 5
        ):
            raise ValueError(f"Unexpected shape for {name}")
    return [
        [
            Neighbor(
                id=int(outputs["IDS"]["data"][row * 5 + col]),
                title=outputs["TITLES"]["data"][row * 5 + col],
                score=float(outputs["SCORES"]["data"][row * 5 + col]),
            )
            for col in range(5)
        ]
        for row in range(len(queries))
    ]


def check_local(
    queries: Sequence[str], neighbors: list[list[Neighbor]], directory: Path
) -> None:
    """Check IDs, titles and scores against the same artifacts searched locally."""
    import numpy as np

    from similar_questions.search import SearchEngine

    result = SearchEngine(directory).search(queries)
    if (
        not np.array_equal(result.ids, [[n.id for n in row] for row in neighbors])
        or not np.array_equal(
            result.titles, [[n.title for n in row] for row in neighbors]
        )
        or not np.allclose(
            result.scores,
            [[n.score for n in row] for row in neighbors],
            atol=1e-5,
            rtol=1e-5,
        )
    ):
        raise ValueError("Triton results differ from local search")


def main() -> None:
    """Print top-five results, optionally checking parity with local inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("queries", nargs="+")
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--check-local", type=Path)
    args = parser.parse_args()
    try:
        neighbors = query_triton(args.queries, url=args.url, timeout=args.timeout)
        if args.check_local is not None:
            check_local(args.queries, neighbors, args.check_local)
            print("Triton results match local search", file=sys.stderr)
    except (URLError, RuntimeError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(
        json.dumps(
            [
                {"query": query, "neighbors": [asdict(n) for n in row]}
                for query, row in zip(args.queries, neighbors, strict=True)
            ],
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
