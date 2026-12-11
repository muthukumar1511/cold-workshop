"""Run the Task 1 (GP regression) demo and save its plot.

Builds a random 2-D field, sweeps the number of measured points, and plots
RMSE against the number of measurements plus the reconstructed field.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.plot import plot_task1  # noqa: E402

if __name__ == "__main__":
    plot_task1()
