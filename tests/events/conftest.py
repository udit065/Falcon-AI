import sys
from pathlib import Path

# Makes results_helpers importable, which makes the prices and the stored quarters.
sys.path.insert(0, str(Path(__file__).parents[1] / "fundamentals"))
