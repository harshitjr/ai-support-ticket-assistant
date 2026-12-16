"""Turn a gold file (list of {"input", "gold"}) into a JSONL file of ticket inputs for `predict`.

    python scripts/make_input.py data/tickets/practice_tickets.json practice_input.jsonl
"""
import json
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    items = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    with open(sys.argv[2], "w", encoding="utf-8") as fh:
        for it in items:
            fh.write(json.dumps(it["input"], ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} tickets to {sys.argv[2]}")


if __name__ == "__main__":
    main()
