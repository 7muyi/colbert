from __future__ import annotations

from pathlib import Path

from .loader import load_corpus, load_qrels, load_queries


Sample = tuple[str, str] | tuple[str, str, tuple[str, ...]]


class IRDataset:
    """In-memory retrieval samples backed by query, corpus, and TSV files.

    Each non-empty TSV row has the form ``qid<TAB>pos_did`` followed by
    negative document IDs. Only the first ``n_negatives`` IDs are used for
    each sample.
    """

    def __init__(
        self,
        query_path: str | Path,
        corpus_path: str | Path,
        triplet_path: str | Path,
        n_negatives: int = 1,
    ) -> None:
        if n_negatives < 0:
            raise ValueError("n_negatives must be non-negative")

        queries = load_queries(str(query_path))
        corpus = load_corpus(str(corpus_path))
        self._samples = self._load_samples(
            triplet_path,
            queries,
            corpus,
            n_negatives,
        )

    @staticmethod
    def _load_samples(
        path: str | Path,
        queries: dict[str, str],
        corpus: dict[str, str],
        n_negatives: int,
    ) -> list[Sample]:
        samples: list[Sample] = []

        # Resolve IDs once during loading so item access does no parsing or
        # dictionary lookup in the DataLoader hot path.
        with open(path, "r", encoding="utf-8") as file:
            for line_number, raw_line in enumerate(file, start=1):
                line = raw_line.rstrip("\r\n")
                if not line.strip():
                    continue

                fields = line.split("\t")
                if len(fields) < 2 or not fields[0] or not fields[1]:
                    raise ValueError(
                        f"Invalid sample in {path} at line {line_number}: "
                        "expected non-empty qid and pos_did"
                    )

                qid, positive_did = fields[:2]

                try:
                    query = queries[qid]
                except KeyError as error:
                    raise KeyError(
                        f"Unknown qid {qid!r} in {path} at line {line_number}"
                    ) from error

                try:
                    positive = corpus[positive_did]
                except KeyError as error:
                    raise KeyError(
                        f"Unknown positive did {positive_did!r} in {path} "
                        f"at line {line_number}"
                    ) from error

                if n_negatives == 0:
                    samples.append((query, positive))
                    continue

                negative_dids = fields[2:]
                if any(not did for did in negative_dids):
                    raise ValueError(
                        f"Invalid sample in {path} at line {line_number}: "
                        "negative document IDs must not be empty"
                    )
                if len(negative_dids) < n_negatives:
                    raise ValueError(
                        f"Invalid sample in {path} at line {line_number}: "
                        f"expected at least {n_negatives} negative document IDs, "
                        f"got {len(negative_dids)}"
                    )
                try:
                    negatives = tuple(
                        corpus[did] for did in negative_dids[:n_negatives]
                    )
                except KeyError as error:
                    missing_did = error.args[0]
                    raise KeyError(
                        f"Unknown negative did {missing_did!r} in {path} "
                        f"at line {line_number}"
                    ) from error
                samples.append((query, positive, negatives))

        return samples

    def __len__(self) -> int:
        return len(self._samples)

    def __getitem__(self, index: int) -> dict[str, str | list[str]]:
        sample_data = self._samples[index]
        query, positive = sample_data[:2]
        sample: dict[str, str | list[str]] = {
            "query": query,
            "positive": positive,
        }
        if len(sample_data) == 3:
            sample["negatives"] = list(sample_data[2])
        return sample


class EvalDataset:
    """Queries, a complete corpus, and graded relevance judgments.

    Unlike :class:`IRDataset`, this dataset preserves query and document IDs
    because retrieval metrics must map ranked documents back to qrels. Queries
    without a positive judgment are excluded from evaluation and counted in
    :attr:`skipped_query_count`.
    """

    def __init__(
        self,
        query_path: str | Path,
        corpus_path: str | Path,
        qrels_path: str | Path,
    ) -> None:
        queries = load_queries(str(query_path))
        corpus = load_corpus(str(corpus_path))
        qrels = load_qrels(str(qrels_path))

        if not corpus:
            raise ValueError("The evaluation corpus must not be empty")

        unknown_queries = sorted(set(qrels).difference(queries))
        if unknown_queries:
            preview = ", ".join(repr(qid) for qid in unknown_queries[:5])
            raise ValueError(f"Qrels reference unknown query IDs: {preview}")

        unknown_documents = sorted(
            {
                did
                for judgments in qrels.values()
                for did in judgments
                if did not in corpus
            }
        )
        if unknown_documents:
            preview = ", ".join(repr(did) for did in unknown_documents[:5])
            raise ValueError(f"Qrels reference unknown document IDs: {preview}")

        invalid_relevance = next(
            (
                (qid, did, relevance)
                for qid, judgments in qrels.items()
                for did, relevance in judgments.items()
                if not isinstance(relevance, int) or relevance < 0
            ),
            None,
        )
        if invalid_relevance is not None:
            qid, did, relevance = invalid_relevance
            raise ValueError(
                "Qrel relevance must be a non-negative integer; "
                f"got {relevance!r} for query {qid!r}, document {did!r}"
            )

        query_ids = [
            qid
            for qid in queries
            if any(relevance > 0 for relevance in qrels.get(qid, {}).values())
        ]
        if not query_ids:
            raise ValueError(
                "The evaluation dataset has no queries with positive judgments"
            )

        self.query_ids = tuple(query_ids)
        self.queries = tuple(queries[qid] for qid in query_ids)
        self.document_ids = tuple(corpus)
        self.documents = tuple(corpus.values())
        self.qrels = {qid: dict(qrels[qid]) for qid in query_ids}
        self.skipped_query_count = len(queries) - len(query_ids)
