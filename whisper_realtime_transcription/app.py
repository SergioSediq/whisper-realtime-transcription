import sys
from .gui import main as _main


def main() -> None:
    """Entry point wrapper used by both CLI script and python -m."""
    _main()


if __name__ == "__main__":
    main()

