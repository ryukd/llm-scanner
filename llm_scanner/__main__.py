"""Entry point for `python -m llm_scanner`."""

import sys

from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
