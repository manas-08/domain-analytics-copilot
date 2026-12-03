"""Re-apply generation rules to an existing predictions JSONL and write it out.

Used to measure rule/intent upgrades without reloading the model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analytics_copilot.generation.rules import apply_generation_rules


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--dialect", default="sqlite")
    args = parser.parse_args()

    lines = args.predictions.read_text(encoding="utf-8").splitlines()
    rewritten = 0
    with args.output.open("w", encoding="utf-8") as handle:
        for line in lines:
            if not line.strip():
                continue
            record = json.loads(line)
            original = record.get("predicted_sql", "")
            question = record.get("question", "")
            parameters = record.get("parameters") or {}
            updated = apply_generation_rules(
                original,
                question,
                parameters,
                dialect=args.dialect,
            )
            if updated != original:
                rewritten += 1
            record["predicted_sql"] = updated
            record["rules_rewritten"] = updated != original
            handle.write(json.dumps(record, ensure_ascii=True) + "\n")
    print(f"wrote {args.output} ({rewritten} statements rewritten)")


if __name__ == "__main__":
    main()
