"""Run the Task 3 (lawnmower vs myopic) budget comparison and save its plot."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.plot import plot_task3  # noqa: E402

if __name__ == "__main__":
    plot_task3()
