"""Describe and chart the rows a query actually returned.

Nothing in this module calls a language model. Every number in the text
comes from the result rows.
"""

import json
from collections.abc import Sequence
from typing import Any

import plotly.graph_objects as go


def explain_rows(
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
    *,
    truncated: bool = False,
) -> str:
    """Describe ``rows`` using only those values.

    Args:
        columns: Column names in result order.
        rows: Result records.
        truncated: Whether the executor dropped rows past its limit.

    Returns:
        A short factual summary.
    """
    if not rows:
        return "The query returned no rows."
    row_word = "row" if len(rows) == 1 else "rows"
    lines = [f"The query returned {len(rows)} {row_word}."]
    for row in rows[:5]:
        pairs = ", ".join(
            f"{column}={_format_value(value)}" for column, value in zip(columns, row)
        )
        lines.append(pairs)
    if len(rows) > 5:
        lines.append(f"{len(rows) - 5} more rows were returned.")
    for index, column in enumerate(columns):
        numbers = [
            row[index]
            for row in rows
            if isinstance(row[index], (int, float)) and not isinstance(row[index], bool)
        ]
        if len(numbers) == len(rows) and numbers:
            lines.append(f"{column} ranges from {min(numbers)} to {max(numbers)}.")
    if truncated:
        lines.append(f"Results were limited to {len(rows)} rows.")
    return "\n".join(lines)


def explain_rejection(errors: Sequence[str]) -> str:
    """Describe why a statement was not executed."""
    if not errors:
        return "The query was not executed."
    return "The query was not executed. " + " ".join(errors)


def build_chart(
    columns: Sequence[str],
    rows: Sequence[Sequence[Any]],
) -> dict[str, Any] | None:
    """Build a bar chart when the result is one label column and one number.

    Args:
        columns: Column names.
        rows: Result records.

    Returns:
        A Plotly figure dictionary, or None when the shape does not fit a bar chart.
    """
    if len(columns) < 2 or not rows:
        return None
    labels: list[str] = []
    values: list[int | float] = []
    for row in rows:
        label = row[0]
        value = row[1]
        if not isinstance(label, str):
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        labels.append(label)
        values.append(value)
    figure = go.Figure(
        data=[go.Bar(x=labels, y=values, name=columns[1])],
    )
    figure.update_layout(
        title=f"{columns[1]} by {columns[0]}",
        xaxis_title=columns[0],
        yaxis_title=columns[1],
    )
    return json.loads(figure.to_json())


def _format_value(value: Any) -> str:
    if value is None:
        return "NULL"
    return str(value)
