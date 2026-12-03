"""Build a frozen Spider cross-schema evaluation subset.

Spider is not downloaded here. Point ``--spider-root`` at an unzipped Spider
release that contains ``tables.json``, ``dev.json`` or ``train_spider.json``,
and the ``database/`` folder of SQLite files.

The output JSONL never enters training. Each row keeps ``db_id``,
``database_path``, ``schema_id``, ``question``, ``sql``, and ``split:
cross_schema``.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import defaultdict
from pathlib import Path


def _load_questions(spider_root: Path) -> list[dict]:
    """Load Spider questions from available split files.

    Prefer combining ``dev.json`` and ``train_spider.json`` when both exist.
    This project never trains on Spider, so both splits are fair for a
    cross-schema fitness check.
    """
    records: list[dict] = []
    for name in ("dev.json", "train_spider.json", "train_others.json"):
        path = spider_root / name
        if path.exists():
            records.extend(json.loads(path.read_text(encoding="utf-8")))
    if records:
        return records
    raise FileNotFoundError(
        f"No Spider question file found under {spider_root}. "
        "Expected dev.json or train_spider.json."
    )


def _database_path(spider_root: Path, db_id: str) -> Path:
    candidate = spider_root / "database" / db_id / f"{db_id}.sqlite"
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Missing SQLite file for db_id={db_id}: {candidate}")


def prepare_subset(
    spider_root: Path,
    *,
    max_examples: int,
    max_per_schema: int,
    seed: int,
) -> list[dict]:
    """Sample read-style Spider questions across multiple schemas."""
    questions = _load_questions(spider_root)
    by_db: dict[str, list[dict]] = defaultdict(list)
    for item in questions:
        query = (item.get("query") or item.get("SQL") or "").strip()
        if not query:
            continue
        upper = query.upper()
        if not upper.startswith("SELECT"):
            continue
        if any(token in upper for token in (" INSERT ", " UPDATE ", " DELETE ", " DROP ")):
            continue
        db_id = item["db_id"]
        by_db[db_id].append(item)

    rng = random.Random(seed)
    db_ids = sorted(by_db)
    rng.shuffle(db_ids)
    selected: list[dict] = []
    for db_id in db_ids:
        if len(selected) >= max_examples:
            break
        db_path = _database_path(spider_root, db_id)
        pool = list(by_db[db_id])
        rng.shuffle(pool)
        take = min(max_per_schema, max_examples - len(selected), len(pool))
        for item in pool[:take]:
            selected.append(
                {
                    "question": item["question"],
                    "sql": (item.get("query") or item.get("SQL") or "").strip(),
                    "schema_id": f"spider:{db_id}",
                    "db_id": db_id,
                    "database_path": str(db_path),
                    "split": "cross_schema",
                    "source": "spider",
                }
            )
    return selected


def main() -> None:
    """Write a Spider subset JSONL and optionally copy SQLite files."""
    parser = argparse.ArgumentParser(description="Prepare a Spider eval subset.")
    parser.add_argument("--spider-root", required=True)
    parser.add_argument("--output", default="data/cross_schema/spider_subset.jsonl")
    parser.add_argument("--copy-db-dir", default="data/cross_schema/spider_dbs")
    parser.add_argument("--max-examples", type=int, default=120)
    parser.add_argument("--max-per-schema", type=int, default=4)
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    spider_root = Path(args.spider_root)
    records = prepare_subset(
        spider_root,
        max_examples=args.max_examples,
        max_per_schema=args.max_per_schema,
        seed=args.seed,
    )
    if not records:
        raise SystemExit("No Spider examples selected.")

    copy_dir = Path(args.copy_db_dir)
    copy_dir.mkdir(parents=True, exist_ok=True)
    rewritten: list[dict] = []
    for record in records:
        src = Path(record["database_path"])
        dest = copy_dir / f"{record['db_id']}.sqlite"
        if not dest.exists():
            shutil.copy2(src, dest)
        item = dict(record)
        item["database_path"] = str(dest)
        rewritten.append(item)

    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for record in rewritten:
            handle.write(json.dumps(record) + "\n")
    schemas = {record["db_id"] for record in rewritten}
    print(
        f"wrote {len(rewritten)} examples across {len(schemas)} schemas to {destination}"
    )


if __name__ == "__main__":
    main()
