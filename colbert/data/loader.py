import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from colbert.utils.logging_utils import get_logger


logger = get_logger(__name__)


def _records(path: str) -> Iterator[tuple[int, list[str] | dict[str, Any]]]:
    """Yield non-empty TSV fields or JSON objects with source line numbers."""
    suffix = Path(path).suffix.lower()
    if suffix not in {".tsv", ".jsonl"}:
        raise ValueError("Unsupported file type; expected .tsv or .jsonl")

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = line.rstrip("\r\n").split("\t") if suffix == ".tsv" else json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON in {path} at line {line_number}") from error
            yield line_number, record


def _require_text(record: dict[str, Any], key: str, path: str, line_number: int) -> str:
    value = record.get(key)
    if not isinstance(value, str):
        raise ValueError(f"Expected string field {key!r} in {path} at line {line_number}")
    return value


def load_queries(path: str) -> dict[str, str]:
    logger.info("Loading queries from %s ...", path)
    queries: dict[str, str] = {}
    for line_number, record in _records(path):
        if isinstance(record, list):
            if len(record) < 2:
                raise ValueError(f"Expected qid and query in {path} at line {line_number}")
            qid, query = record[:2]
        else:
            qid = _require_text(record, "_id", path, line_number)
            query = _require_text(record, "text", path, line_number)
        queries[qid] = query
    logger.info("Loaded %d queries.", len(queries))
    return queries


def load_corpus(path: str) -> dict[str, str]:
    logger.info("Loading documents from %s ...", path)
    documents: dict[str, str] = {}
    for line_number, record in _records(path):
        if isinstance(record, list):
            if len(record) < 2:
                raise ValueError(f"Expected did and document in {path} at line {line_number}")
            did, document = record[:2]
            title = record[2] if len(record) > 2 else None
        else:
            did = _require_text(record, "_id", path, line_number)
            document = _require_text(record, "text", path, line_number)
            title = record.get("title")
            if title is not None and not isinstance(title, str):
                raise ValueError(f"Expected string field 'title' in {path} at line {line_number}")
        documents[did] = f"{title}|{document}" if title is not None else document
    logger.info("Loaded %d documents.", len(documents))
    return documents


def load_qrels(path: str) -> dict[str, dict[str, int]]:
    logger.info("Loading qrels from %s ...", path)
    qrels: dict[str, dict[str, int]] = {}
    for line_number, record in _records(path):
        if not isinstance(record, list) or len(record) not in {3, 4}:
            raise ValueError(f"Expected three or four TSV fields in {path} at line {line_number}")
        qid, did, score = record[0], record[-2], record[-1]
        if score == "score":
            continue
        try:
            qrels.setdefault(qid, {})[did] = int(score)
        except ValueError as error:
            raise ValueError(f"Invalid relevance score in {path} at line {line_number}") from error
    logger.info("Loaded qrels for %d unique queries.", len(qrels))
    return qrels
