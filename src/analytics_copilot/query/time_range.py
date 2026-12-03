"""Resolve relative dates mentioned in a question.

The generator is asked to emit named parameters instead of inventing
timestamps. This module supplies the values for those parameters.
"""

from datetime import datetime


def resolve_time_parameters(question: str, now: datetime) -> dict[str, str]:
    """Bind date parameters for relative phrases in ``question``.

    Args:
        question: Natural-language question.
        now: Clock value. "this month" uses this value's year and month.

    Returns:
        A mapping such as ``start_date`` and ``end_date``. The values are
        ``YYYY-MM-DD HH:MM:SS`` text. An empty mapping means the question
        did not use a supported phrase.
    """
    if "this month" not in question.lower():
        return {}
    start = now.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
    if start.month == 12:
        end = start.replace(year=start.year + 1, month=1)
    else:
        end = start.replace(month=start.month + 1)
    return {
        "start_date": start.strftime("%Y-%m-%d %H:%M:%S"),
        "end_date": end.strftime("%Y-%m-%d %H:%M:%S"),
    }
