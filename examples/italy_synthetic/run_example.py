"""
Italian synthetic example for PyARC v2.

Trains a v2 model on 400 synthetic Italian residential users, reconstructs the hourly
profiles of 100 other users from their monthly F1/F2/F3 bills, and compares the
reconstructed aggregate with the true one. Everything is written in this folder, under
`output/`, so the main data folders of PyARC are left untouched.

Usage (from any folder):
    python examples/italy_synthetic/run_example.py
    python examples/italy_synthetic/run_example.py --mode clustering
"""

import argparse
import shutil
import sys
from argparse import Namespace
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "PyARC"))
sys.path.insert(0, str(ROOT / "tools"))

import pyarc_v2  # noqa: E402
import pyarc_test  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Italian synthetic example of PyARC v2")
    parser.add_argument("--mode", choices=["regression", "clustering"], default="regression")
    args = parser.parse_args()

    out = HERE / "output"
    model_dir, plots_dir = out / "model", out / "plots"
    holidays = HERE / "holidays.csv"

    pyarc_v2.train(mode=args.mode, train_dir=str(HERE / "train"), model_dir=str(model_dir),
                   plots_dir=str(plots_dir), holidays_path=str(holidays))
    pyarc_v2.reconstruct(input_dir=str(HERE / "test"), model_dir=str(model_dir), output_dir=str(out),
                         plots_dir=str(plots_dir), holidays_path=str(holidays))

    #Lorenzo Giannuzzo: the true aggregate of the 100 test users is shipped with the example,
    # so the comparison needs no hourly data of the test users
    shutil.copy(HERE / "test" / "true_aggregate.csv", out / "True Aggregated Data.csv")
    print("\n ~ Comparing reconstructed and true aggregate...")
    pyarc_test.cmd_compare(Namespace(output_dir=str(out), plots_dir=str(plots_dir)))
    print(f"\nExample completed. Results are in '{out}'.")


if __name__ == "__main__":
    main()
