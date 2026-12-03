"""Write default/alt_a/alt_b SQLite files for multi-database execution checks."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

from analytics_copilot.domain.seed import write_sample_database

VARIANTS = ("default", "alt_a", "alt_b")
FIXED_NOW = datetime(2026, 10, 30, 12, 0, 0)


def main() -> None:
    """Create three seeded SQLite databases under ``--output-dir``."""
    parser = argparse.ArgumentParser(
        description="Seed default/alt_a/alt_b monitoring databases."
    )
    parser.add_argument("--output-dir", default="data/eval_variants")
    parser.add_argument("--now", default="2026-10-30T12:00:00")
    args = parser.parse_args()
    clock = datetime.fromisoformat(args.now)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    for variant in VARIANTS:
        path = output_dir / f"{variant}.db"
        url = f"sqlite:///{path.as_posix()}"
        write_sample_database(url, now=clock, variant=variant)
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
