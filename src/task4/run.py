"""Run Task 4 plots.  Usage: python run.py [4a|4b|both]"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.plot import plot_task4a, plot_task4b  # noqa: E402

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "both"
    if which in ("4a", "both"):
        plot_task4a()
    if which in ("4b", "both"):
        plot_task4b()
