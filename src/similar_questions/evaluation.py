"""Ground truth and retrieval metrics for held-out Stack Exchange titles."""

from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

import polars as pl

from similar_questions.search import TOP_K


@dataclass(frozen=True)
class EvaluationSet:
    """Keep direct duplicates separate from transitive component membership."""

    queries: dict[int, str]
    targets: dict[int, set[int]]
    labels: dict[int, int]
    catalog_ids: set[int]
    component_sizes: Counter[int]

    @classmethod
    def from_frames(cls, dataset: pl.DataFrame, pairs: pl.DataFrame) -> "EvaluationSet":
        """Prepare all eligible queries and expected IDs before searching.

        A question is eligible for component overlap if its component occurs
        in the catalog. Only questions with a direct edge into the catalog
        contribute to Hit@5. Both endpoints of an edge can be the query.
        """
        by_title = dict(dataset.select("title", "index").iter_rows())
        labels = dict(dataset.select("index", "label").iter_rows())
        if len(by_title) != dataset.height or len(labels) != dataset.height:
            raise ValueError("Expected distinct titles and IDs")
        catalog_ids = set(dataset.filter(pl.col("in_index"))["index"])
        sizes = Counter(labels[node] for node in catalog_ids)
        queries = {
            node: title
            for title, node in by_title.items()
            if node not in catalog_ids and labels[node] in sizes
        }
        targets = defaultdict(set)
        for left, right in pairs.select("title1", "title2").iter_rows():
            a, b = by_title[left], by_title[right]
            if (a in catalog_ids) == (b in catalog_ids):
                continue
            query, target = (b, a) if a in catalog_ids else (a, b)
            if labels[query] != labels[target]:
                raise ValueError("Duplicate pair spans different components")
            targets[query].add(target)
        return cls(queries, dict(targets), labels, catalog_ids, sizes)

    def score(self, query: int, neighbors: Sequence[int]) -> tuple[bool | None, float]:
        """Return a direct hit (None if ineligible) and component overlap at five."""
        if query not in self.queries:
            raise ValueError("Expected a held-out query with an indexed component")
        if len(neighbors) != TOP_K or len(set(neighbors)) != TOP_K:
            raise ValueError(f"Expected {TOP_K} distinct neighbors")
        if not self.catalog_ids.issuperset(neighbors):
            raise ValueError("Neighbor outside the catalog")
        expected = self.targets.get(query)
        hit = None if expected is None else not expected.isdisjoint(neighbors)
        label = self.labels[query]
        matches = sum(self.labels[node] == label for node in neighbors)
        return hit, matches / min(TOP_K, self.component_sizes[label])
