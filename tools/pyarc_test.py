"""
Test PyARC reconstruction against known hourly profiles.

Step 1, bills: from known hourly profiles, compute the monthly energy per ToU band as a
bill would report it, using the same ToU file and holidays given to PyARC, and write:
  - <input-dir>/data.csv                       the bills PyARC reconstructs from
  - <output-dir>/True Aggregated Data.csv      the true aggregate typical day of each month

Step 2, compare: after the reconstruction, compare <output-dir>/Aggregated Data.csv with the
true aggregate and write <output-dir>/Reconstruction Metrics.csv and
<plots-dir>/Reconstruction_vs_True.png.

Hourly profiles are accepted in two formats:
  - one CSV in the PyARC training format (User, Year, Month, Day, Hour, Consumption);
  - a folder with one CSV per user, columns `timestamp,kWh`, timestamps with a UTC offset.

Usage (from the PyARC repository root):
    python tools/pyarc_test.py bills --hourly <file or folder>
    python tools/pyarc_test.py compare
"""

import argparse
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "PyARC"))
from pyarc_v2 import ToUMap, day_type_index, load_holidays  # noqa: E402

BLUE, ORANGE = "#1F4E9C", "#E8833A"
MONTHS = ["January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December"]


def _profile_from_timestamps(path: Path, tz: str) -> pd.DataFrame:
    #Lorenzo Giannuzzo: timestamps are moved to local wall-clock time; the repeated hour of
    # the autumn DST change is summed and the missing hour of the spring change interpolated
    df = pd.read_csv(path)
    ts = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert(tz)
    local = pd.DataFrame({"date": ts.dt.date, "Hour": ts.dt.hour, "Consumption": df["kWh"].to_numpy()})
    local = local.groupby(["date", "Hour"], as_index=False)["Consumption"].sum()
    days = pd.Index(sorted(local["date"].unique()), name="date")
    grid = pd.MultiIndex.from_product([days, range(24)], names=["date", "Hour"])
    local = local.set_index(["date", "Hour"]).reindex(grid)
    local["Consumption"] = local["Consumption"].interpolate(limit_direction="both")
    local = local.reset_index()
    dates = pd.to_datetime(local["date"])
    return pd.DataFrame({"User": path.stem, "Year": dates.dt.year, "Month": dates.dt.month,
                         "Day": dates.dt.day, "Hour": local["Hour"], "Consumption": local["Consumption"]})


def load_hourly(source: str, tz: str, n=None) -> pd.DataFrame:
    src = Path(source)
    if src.is_dir():
        files = sorted(p for p in src.glob("*.csv") if "manifest" not in p.stem)
        if n is not None:
            files = files[:n]
        if not files:
            raise SystemExit(f"No profile CSV found in {src}")
        return pd.concat([_profile_from_timestamps(p, tz) for p in files], ignore_index=True)
    df = pd.read_csv(src)
    if n is not None:
        keep = sorted(df["User"].unique())[:n]
        df = df[df["User"].isin(keep)]
    return df


def cmd_bills(args) -> None:
    hourly = load_hourly(args.hourly, args.tz, args.n)
    tou = ToUMap(pd.read_csv(args.tou))
    holidays = load_holidays(args.holidays)

    #Lorenzo Giannuzzo: one row per user and day, one column per hour
    wide = hourly.pivot_table(index=["User", "Year", "Month", "Day"], columns="Hour",
                              values="Consumption", aggfunc="sum").reindex(columns=range(24)).fillna(0.0)
    wide = wide.reset_index()
    dates = pd.to_datetime(wide[["Year", "Month", "Day"]].rename(columns=str.lower))
    x = wide[list(range(24))].to_numpy()
    masks = tou.masks()[:, day_type_index(dates, holidays), :]

    bills = wide[["User", "Year", "Month"]].copy()
    for b, band in enumerate(tou.bands):
        bills[band] = (x * masks[b]).sum(axis=1)
    bills = bills.groupby(["User", "Year", "Month"], as_index=False)[tou.bands].sum()
    bills[tou.bands] = bills[tou.bands].round(4)

    #Lorenzo Giannuzzo: a month with zero energy has no profile to reconstruct, so it is
    # excluded from the bills and from the true aggregate alike
    zero = bills[tou.bands].sum(axis=1) <= 0
    bills = bills[~zero]
    valid = bills[["User", "Year", "Month"]]

    typical = wide.merge(valid, on=["User", "Year", "Month"]) \
        .groupby(["User", "Year", "Month"])[list(range(24))].mean()
    true_agg = typical.groupby(level=["Year", "Month"]).sum().stack().reset_index()
    true_agg.columns = ["Year", "Month", "Hour", "True load"]

    os.makedirs(args.input_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    bills_path = Path(args.input_dir) / "data.csv"
    true_path = Path(args.output_dir) / "True Aggregated Data.csv"
    bills.to_csv(bills_path, index=False)
    true_agg.to_csv(true_path, index=False)
    print(f"Users: {bills['User'].nunique()}, bill rows: {len(bills)}, zero months excluded: {int(zero.sum())}")
    print(f"Written {bills_path}")
    print(f"Written {true_path}")


def cmd_compare(args) -> None:
    out = Path(args.output_dir)
    rec = pd.read_csv(out / "Aggregated Data.csv")
    true = pd.read_csv(out / "True Aggregated Data.csv")
    df = true.merge(rec, on=["Year", "Month", "Hour"], how="inner")
    if df.empty:
        raise SystemExit("No overlap between reconstructed and true data: run the reconstruction first.")

    #Lorenzo Giannuzzo: the shape of each typical day is compared after normalizing both
    # curves to unit daily energy, while the scale is reported separately as an energy ratio
    g = df.groupby(["Year", "Month"])
    df["True shape"] = df["True load"] / g["True load"].transform("sum")
    df["Reconstructed shape"] = df["Aggregate load"] / g["Aggregate load"].transform("sum")

    rows = []
    for (y, m), d in df.groupby(["Year", "Month"]):
        err = d["Reconstructed shape"] - d["True shape"]
        mean_true = d["True shape"].mean()
        rows.append({
            "Year": y, "Month": m,
            "NMAE shape (%)": 100 * err.abs().mean() / mean_true,
            "NRMSE shape (%)": 100 * np.sqrt((err ** 2).mean()) / mean_true,
            "Peak hour true": int(d.loc[d["True load"].idxmax(), "Hour"]),
            "Peak hour reconstructed": int(d.loc[d["Aggregate load"].idxmax(), "Hour"]),
            "Energy ratio reconstructed/true": d["Aggregate load"].sum() / d["True load"].sum(),
        })
    metrics = pd.DataFrame(rows)
    overall = metrics.drop(columns=["Year", "Month"]).mean(numeric_only=True)
    overall_row = {"Year": "All", "Month": "All", **overall.round(4).to_dict()}
    metrics = pd.concat([metrics.round(4), pd.DataFrame([overall_row])], ignore_index=True)
    metrics.to_csv(out / "Reconstruction Metrics.csv", index=False)

    months = df[["Year", "Month"]].drop_duplicates().values.tolist()
    ncol = 4
    nrow = int(np.ceil(len(months) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), sharex=True, sharey=True,
                             squeeze=False)
    for ax, (y, m) in zip(axes.flat, months):
        d = df[(df["Year"] == y) & (df["Month"] == m)]
        ax.plot(d["Hour"], d["True shape"], color=BLUE, lw=2, label="True")
        ax.plot(d["Hour"], d["Reconstructed shape"], color=ORANGE, lw=2, ls="--", label="Reconstructed")
        ax.set_title(f"{MONTHS[int(m) - 1]} {int(y)}")
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.grid(True, alpha=0.3)
    for ax in axes.flat[len(months):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Hour [h]")
    for ax in axes[:, 0]:
        ax.set_ylabel("Share Of Daily Energy [-]")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="upper center", ncol=2, frameon=True, bbox_to_anchor=(0.5, 1.0))
    leg.get_frame().set_edgecolor("black")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    os.makedirs(args.plots_dir, exist_ok=True)
    out_png = Path(args.plots_dir) / "Reconstruction_vs_True.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)

    print(metrics.tail(1).to_string(index=False))
    print(f"Written {out / 'Reconstruction Metrics.csv'}")
    print(f"Written {out_png}")
    return metrics


def build_parser():
    parser = argparse.ArgumentParser(description="Test PyARC reconstruction against known hourly profiles")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_bills = sub.add_parser("bills", help="Build monthly ToU bills and the true aggregate")
    p_bills.add_argument("--hourly", required=True,
                         help="CSV in the PyARC hourly format, or folder with one timestamp,kWh CSV per user")
    p_bills.add_argument("--n", type=int, default=None, help="Use only the first N users")
    p_bills.add_argument("--tz", default="Europe/Rome", help="Local time zone, for timestamp,kWh files")
    p_bills.add_argument("--tou", default=str(ROOT / "data" / "Input Data" / "tou.csv"))
    p_bills.add_argument("--holidays", default=str(ROOT / "data" / "holidays.csv"))
    p_bills.add_argument("--input-dir", default=str(ROOT / "data" / "Input Data"), help="Where data.csv is written")
    p_bills.add_argument("--output-dir", default=str(ROOT / "data" / "Output Data"),
                         help="Where the true aggregate is written")
    p_bills.set_defaults(func=cmd_bills)

    p_cmp = sub.add_parser("compare", help="Compare the reconstruction with the true aggregate")
    p_cmp.add_argument("--output-dir", default=str(ROOT / "data" / "Output Data"))
    p_cmp.add_argument("--plots-dir", default=str(ROOT / "plots"))
    p_cmp.set_defaults(func=cmd_compare)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
