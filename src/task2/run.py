"""Run the Task 2 (mutual information) demo and save its plot."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.plot import plot_task2  # noqa: E402

if __name__ == "__main__":
    plot_task2()
