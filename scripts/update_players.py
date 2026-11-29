"""Continue training on games played since the last run."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuralbball.update import update


def main() -> None:
    update()


if __name__ == "__main__":
    main()
