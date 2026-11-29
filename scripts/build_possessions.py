"""Parse play-by-play into possessions and player-game profiles."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from neuralbball.possessions import build


def main() -> None:
    build()


if __name__ == "__main__":
    main()
