"""Verify query selection, duplicate hits and component overlap."""

import polars as pl
import pytest

from similar_questions.evaluation import EvaluationSet


@pytest.fixture
def cases() -> EvaluationSet:
    dataset = pl.DataFrame(
        {
            "index": [90, 11, 23, 45, 37, 62, 70, 88, 8, 9, 10, 12, 14],
            "title": list("abcdefghijklm"),
            "label": [1, 1, 2, 2, 2, 2, 2, 2, 1, 1, 2, 3, 3],
            "in_index": [True] * 8 + [False] * 5,
        }
    )
    pairs = pl.DataFrame(
        {
            "title1": ["a", "i", "i", "a", "j", "k", "l"],
            "title2": ["i", "b", "a", "b", "i", "c", "m"],
        }
    )
    return EvaluationSet.from_frames(dataset, pairs)


def test_undirected_unique_targets(cases: EvaluationSet) -> None:
    assert cases.queries == {8: "i", 9: "j", 10: "k"}
    assert cases.targets == {8: {90, 11}, 10: {23}}
    assert cases.component_sizes == {1: 2, 2: 6}


@pytest.mark.parametrize(
    ("query", "neighbors", "hit", "overlap"),
    [
        (8, [23, 45, 62, 37, 11], True, 1 / 2),
        (8, [90, 11, 23, 45, 62], True, 1.0),
        (8, [23, 45, 62, 37, 70], False, 0.0),
        (9, [90, 11, 23, 45, 62], None, 1.0),
        (10, [45, 62, 37, 70, 88], False, 1.0),
        (10, [11, 90, 62, 23, 88], True, 3 / 5),
    ],
)
def test_score(
    cases: EvaluationSet,
    query: int,
    neighbors: list[int],
    hit: bool | None,
    overlap: float,
) -> None:
    assert cases.score(query, neighbors) == (hit, overlap)


@pytest.mark.parametrize("query", [90, 12, 999])
def test_ineligible_query(cases: EvaluationSet, query: int) -> None:
    with pytest.raises(ValueError, match="held-out"):
        cases.score(query, [90, 11, 23, 45, 62])


@pytest.mark.parametrize(
    "neighbors", [[11, 23], [11, 11, 23, 45, 62], [12, 11, 23, 45, 62]]
)
def test_invalid_neighbors(cases: EvaluationSet, neighbors: list[int]) -> None:
    with pytest.raises(ValueError):
        cases.score(8, neighbors)
