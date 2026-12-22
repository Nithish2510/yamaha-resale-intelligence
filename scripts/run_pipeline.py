"""Generate data, train the model, and write report artifacts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from yamaha_resale.generate_data import save_dataset
from yamaha_resale.modeling import train_and_evaluate
from yamaha_resale.reporting import create_figures, write_summary
from yamaha_resale.paths import DATA_PATH, REPORTS_DIR


def main() -> None:
    path = save_dataset(DATA_PATH, rows=10_000, seed=42)
    print(f"Generated synthetic dataset: {path}")
    metrics = train_and_evaluate()
    print("Temporal holdout metrics:", metrics)
    for figure in create_figures():
        print(f"Created {figure}")
    write_summary(REPORTS_DIR)


if __name__ == "__main__":
    main()
