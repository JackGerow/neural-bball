"""Parse data/raw/injuries.txt into data/raw/injuries.csv."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuralbball.injuries import parse_report, write_csv


def main() -> None:
    rows = parse_report()
    path = write_csv(rows)
    matched = sum(1 for row in rows if row["person_id"])
    unmatched = [row["name"] for row in rows if not row["person_id"]]
    print(f"Wrote {len(rows)} injuries to {path} ({matched} matched to a player id)")
    if unmatched:
        print("Unmatched:", ", ".join(unmatched))


if __name__ == "__main__":
    main()
