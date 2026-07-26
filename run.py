#!/usr/bin/env python3
"""Launcher: ``python run.py [folder] [options]``.

Equivalent to ``python -m folder_assistant`` but works from anywhere.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from folder_assistant.__main__ import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
