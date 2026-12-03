"""Retrieve verified question/SQL pairs for few-shot prompting.

Examples are scored with the same light lexical + character-trigram hybrid
used for schema retrieval. No embedding model is loaded. Locked and test
rows must never be placed in the store.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

_TOKEN = re.compile(r"[a-z0-9_]+")
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "of",
        "to",
        "for",
        "and",
        "or",
        "in",
        "on",
        "this",
        "that",
        "which",
        "what",
        "who",
        "how",
        "many",
        "with",
        "by",
        "from",
        "are",
        "is",
        "was",
        "were",
        "be",
        "did",
        "does",
        "do",
        "each",
        "per",
        "show",
        "list",
        "give",
        "me",
        "please",
    }
)


@dataclass(frozen=True)
class FewShotExample:
    """One verified natural-language question and its SQL."""

    question: str
    sql: str
    schema_id: str = ""


class FewShotStore:
    """In-memory pool of verified examples for prompt retrieval."""

    def __init__(self, examples: list[FewShotExample]) -> None:
        self.examples = tuple(examples)

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        *,
        allowed_splits: set[str] | None = None,
    ) -> FewShotStore:
        """Load examples from a JSONL file.

        Args:
            path: JSONL with ``question``, ``sql`` (or ``gold_sql``), optional
                ``schema_id`` and ``split``.
            allowed_splits: When set, only rows whose ``split`` is in this set
                are kept. Use ``{"train", "validation"}`` for the monitoring
                file so locked/test rows stay out of the prompt.
        """
        records: list[FewShotExample] = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            split = row.get("split", "")
            if allowed_splits is not None and split not in allowed_splits:
                continue
            question = str(row.get("question", "")).strip()
            sql = str(row.get("sql") or row.get("gold_sql") or "").strip()
            if not question or not sql:
                continue
            records.append(
                FewShotExample(
                    question=question,
                    sql=sql,
                    schema_id=str(row.get("schema_id") or row.get("db_id") or ""),
                )
            )
        return cls(records)

    def retrieve(
        self,
        question: str,
        *,
        limit: int = 3,
        schema_id: str | None = None,
        exclude_questions: set[str] | None = None,
    ) -> list[FewShotExample]:
        """Return the most similar verified examples for ``question``."""
        if limit < 1 or not self.examples:
            return []
        excluded = {item.strip().lower() for item in (exclude_questions or set())}
        excluded.add(question.strip().lower())
        tokens = _tokens(question)
        grams = _char_trigrams(question.lower())
        ranked: list[tuple[float, FewShotExample]] = []
        for example in self.examples:
            if example.question.strip().lower() in excluded:
                continue
            score = _similarity(example.question, tokens, grams)
            if schema_id and example.schema_id == schema_id:
                score += 0.75
            if score <= 0:
                continue
            ranked.append((score, example))
        ranked.sort(key=lambda item: (-item[0], item[1].question.lower()))
        return [example for _score, example in ranked[:limit]]


def format_few_shot_block(examples: list[FewShotExample]) -> str:
    """Render examples for insertion into the user prompt."""
    if not examples:
        return ""
    parts = ["Examples:"]
    for index, example in enumerate(examples, start=1):
        parts.append(f"Example {index} question:\n{example.question}")
        parts.append(f"Example {index} SQL:\n{example.sql}")
    return "\n".join(parts) + "\n"


def _similarity(candidate: str, tokens: set[str], grams: set[str]) -> float:
    candidate_tokens = _tokens(candidate)
    lexical = float(len(tokens & candidate_tokens))
    if not grams:
        return lexical
    soft = len(grams & _char_trigrams(candidate.lower())) / len(grams)
    return lexical + (0.35 * soft)


def _tokens(text: str) -> set[str]:
    return {
        token for token in _TOKEN.findall(text.lower()) if token not in _STOPWORDS
    }


def _char_trigrams(text: str) -> set[str]:
    cleaned = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    if not cleaned:
        return set()
    padded = f"  {cleaned} "
    return {padded[index : index + 3] for index in range(len(padded) - 2)}
