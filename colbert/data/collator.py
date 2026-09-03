from __future__ import annotations

from typing import Callable


class Collator:
    """Group retrieval samples and tokenize queries and documents separately.

    Example::

        [{"query": "q1", "positive": "p1", "negatives": "n1"},
         {"query": "q2", "positive": "p2", "negatives": ["n2", "n3"]}]

    is grouped as::

        {
            "query": tokenize_fn(["q1", "q2"], is_query=True),
            "document": tokenize_fn(
                ["p1", "n1", "p2", "n2", "n3"],
                is_query=False,
            ),
        }
    """

    def __init__(
        self,
        tokenize_fn: Callable,
        query_key: str = "query",
        positive_key: str = "positive",
        negative_key: str = "negatives",
    ) -> None:
        self.tokenize_fn = tokenize_fn
        self.query_key = query_key
        self.positive_key = positive_key
        self.negative_key = negative_key

    def __call__(self, features: list[dict[str, object]]) -> dict[str, object]:
        if not features:
            raise ValueError("features must not be empty")

        queries: list[str] = []
        documents: list[str] = []

        query_key = self.query_key
        positive_key = self.positive_key
        negative_key = self.negative_key

        for sample_index, feature in enumerate(features):
            if query_key not in feature:
                raise KeyError(
                    f"Sample {sample_index} is missing required field {query_key!r}"
                )
            query = feature[query_key]
            if not isinstance(query, str):
                raise TypeError(
                    f"Sample {sample_index} field {query_key!r} must be str, "
                    f"got {type(query).__name__}"
                )
            queries.append(query)

            if positive_key not in feature:
                raise KeyError(
                    f"Sample {sample_index} is missing required field {positive_key!r}"
                )
            positive = feature[positive_key]
            if not isinstance(positive, str):
                raise TypeError(
                    f"Sample {sample_index} field {positive_key!r} must be str, "
                    f"got {type(positive).__name__}"
                )
            documents.append(positive)

            if negative_key in feature:
                negatives = feature[negative_key]
                if isinstance(negatives, str):
                    documents.append(negatives)
                elif isinstance(negatives, list):
                    documents.extend(negatives)
                else:
                    raise TypeError(
                        f"Sample {sample_index} field {negative_key!r} must be "
                        f"str or list[str], got {type(negatives).__name__}"
                    )

        return {
            "query": self.tokenize_fn(queries, is_query=True),
            "document": self.tokenize_fn(documents, is_query=False),
        }
