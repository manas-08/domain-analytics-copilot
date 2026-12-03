"""Choose the tables that belong in a prompt for one question.

Hybrid retrieval, no neural model:

1. Lexical overlap of question tokens with table and column names, with
   light plural normalization and a small synonym list.
2. Soft character-trigram similarity against a table "document" (name +
   columns), so near-matches still rank.
3. Foreign-key expansion so a hit on a child table also pulls its parents
   (for example Incidents → Servers) when the limit allows.

No embedding weights are loaded. That keeps retrieval usable alongside a
1.5B CPU generator on a 16 GB machine.
"""

from __future__ import annotations

import re

from analytics_copilot.schema_retrieval.catalog import DatabaseSchema, TableInfo

_TOKEN = re.compile(r"[a-z0-9_]+")
_CAMEL = re.compile(r"([a-z0-9])([A-Z])")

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
        "into",
        "over",
        "under",
        "than",
        "at",
        "it",
        "their",
        "there",
        "have",
        "has",
        "had",
        "experienced",
        "number",
        "highest",
        "lowest",
        "most",
        "least",
        "show",
        "list",
        "give",
        "me",
        "please",
        "during",
        "about",
        "zero",
        "never",
        "both",
        "least",
        "one",
        "currently",
        "appeared",
        "recorded",
        "return",
        "select",
        "name",
        "every",
        "greater",
        "less",
        "than",
        "month",
        "opened",
    }
)

# Extra tokens added when the question uses a domain word that is not itself
# a table or column token.
_SYNONYMS = {
    "host": "hostname",
    "hosts": "hostname",
    "hostname": "hostname",
    "hostnames": "hostname",
    "server": "servers",
    "servers": "servers",
    "incident": "incidents",
    "incidents": "incidents",
    "outage": "incidents",
    "outages": "incidents",
    "ram": "memory",
    "latency": "response",
    "utilization": "resource",
    "utilisation": "resource",
    "usage": "resource",
    "cpu": "cpu",
    "memory": "memory",
    "check": "checks",
    "checks": "checks",
}


def retrieve_relevant_schema(
    schema: DatabaseSchema,
    question: str,
    *,
    limit: int = 4,
) -> DatabaseSchema:
    """Return the tables most related to ``question``.

    Args:
        schema: Full database schema.
        question: Natural-language question.
        limit: Maximum number of tables to return.

    Returns:
        A schema containing the selected tables, highest score first.
        When nothing matches and the database is small, the original schema
        is returned unchanged.
    """
    if limit < 1:
        raise ValueError("limit must be at least 1")
    tokens = _question_tokens(question)
    question_grams = _char_trigrams(question.lower())
    ranked = sorted(
        (
            (_hybrid_score(table, tokens, question_grams), table)
            for table in schema.tables
        ),
        key=lambda item: (-item[0], item[1].name.lower()),
    )
    if ranked and all(score == 0 for score, _table in ranked):
        if len(schema.tables) <= limit:
            return schema
        largest = sorted(
            schema.tables,
            key=lambda table: (-len(table.columns), table.name.lower()),
        )
        return DatabaseSchema(tuple(largest[:limit]))
    chosen = [table for score, table in ranked if score > 0][:limit]
    chosen = _expand_foreign_keys(schema, chosen, limit=limit)
    return DatabaseSchema(tuple(chosen))


def _question_tokens(question: str) -> set[str]:
    """Return question tokens with synonyms, without stemming into FK noise.

    Blanket singularization would turn ``servers`` into ``server`` and then
    match every ``server_id`` column. Synonyms cover the plurals we care
    about (``hostnames`` → ``hostname``) without that side effect.
    """
    tokens = {
        token for token in _TOKEN.findall(question.lower()) if token not in _STOPWORDS
    }
    tokens.update(_SYNONYMS[token] for token in list(tokens) if token in _SYNONYMS)
    return tokens


def _hybrid_score(
    table: TableInfo,
    tokens: set[str],
    question_grams: set[str],
) -> float:
    lexical = float(_lexical_score(table, tokens))
    # Soft trigram similarity only re-ranks lexical hits. Alone it is too
    # noisy on small schemas and would select every table.
    if lexical <= 0:
        return 0.0
    soft = _trigram_score(_table_document(table), question_grams)
    return lexical + (0.35 * soft)


def _lexical_score(table: TableInfo, tokens: set[str]) -> int:
    name_tokens = _name_tokens(table.name)
    column_tokens: set[str] = set()
    for column in table.columns:
        column_tokens.update(_name_tokens(column.name))
    return (2 * len(tokens & name_tokens)) + len(tokens & column_tokens - name_tokens)


def _table_document(table: TableInfo) -> str:
    parts = [table.name]
    parts.extend(column.name for column in table.columns)
    parts.extend(fk.referred_table for fk in table.foreign_keys)
    return " ".join(parts).lower()


def _trigram_score(document: str, question_grams: set[str]) -> float:
    if not question_grams:
        return 0.0
    doc_grams = _char_trigrams(document)
    if not doc_grams:
        return 0.0
    overlap = len(question_grams & doc_grams)
    return overlap / len(question_grams)


def _char_trigrams(text: str) -> set[str]:
    cleaned = re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()
    if not cleaned:
        return set()
    padded = f"  {cleaned} "
    return {padded[index : index + 3] for index in range(len(padded) - 2)}


def _expand_foreign_keys(
    schema: DatabaseSchema,
    chosen: list[TableInfo],
    *,
    limit: int,
) -> list[TableInfo]:
    """Add FK parent tables for selected children while room remains."""
    if not chosen or len(chosen) >= limit:
        return chosen
    selected = list(chosen)
    selected_names = {table.name.lower() for table in selected}
    for table in list(selected):
        for foreign_key in table.foreign_keys:
            key = foreign_key.referred_table.lower()
            if key in selected_names:
                continue
            parent = schema.table(foreign_key.referred_table)
            if parent is None:
                continue
            selected.append(parent)
            selected_names.add(parent.name.lower())
            if len(selected) >= limit:
                return selected
    return selected


def _name_tokens(name: str) -> set[str]:
    spaced = _CAMEL.sub(r"\1 \2", name.replace("_", " "))
    tokens = {part.lower() for part in spaced.split() if part}
    tokens.add(name.lower())
    return tokens
