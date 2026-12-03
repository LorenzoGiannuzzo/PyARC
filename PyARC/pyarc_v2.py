"""
PyARC v2: reconstruction of residential hourly load profiles from monthly
Time-of-Use (ToU) bills.

Compared with the legacy method, v2:
  - normalizes each monthly profile on its energy, so that clusters describe
    shapes rather than load factors;
  - rescales the reconstructed month separately in every ToU band, so that the
    profile returns exactly the energy of each band in the bill;
  - assigns each bill to the clusters with the classifier probabilities (soft
    assignment) instead of a single cluster;
  - models weekdays, Saturdays and Sundays/holidays separately and returns a full
    hourly profile on the calendar of the month;
  - uses features computed on all the bills of a user over the year, plus optional
    contractual power and degree days;
  - offers a direct regression of the profile shape as an alternative to clustering.

Input files (default folders, all configurable)
  Training:        data/Input Training Data/train_data.csv  (User, Year, Month, Day, Hour, Consumption),
                                                            also accepted as train_data.csv.gz
                   data/Input Training Data/train_tou.csv   (Hour, ToU[, DayType])
                   data/Input Training Data/train_info.csv  optional (User[, Year, Month], Power, HDD, CDD)
  Reconstruction:  data/Input Data/data.csv                 (User, Year, Month, <bands>[, Power, HDD, CDD])
                   data/Input Data/tou.csv                  (Hour, ToU[, DayType])
  Both:            data/holidays.csv                        optional (Date), public holidays

DayType values in tou.csv: Weekday, Saturday, Holiday (Sundays and public holidays).
Without the DayType column every day uses the same hour-to-band mapping.
"""

import os
import time

import joblib
import matplotlib
matplotlib.use("agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DAY_TYPES = ["Weekday", "Saturday", "Holiday"]
DEFAULT_TRAIN_DIR = os.path.join(BASE_DIR, "data", "Input Training Data")
DEFAULT_INPUT_DIR = os.path.join(BASE_DIR, "data", "Input Data")
DEFAULT_OUTPUT_DIR = os.path.join(BASE_DIR, "data", "Output Data")
DEFAULT_MODEL_DIR = os.path.join(BASE_DIR, "User-trained Model v2")
PRETRAINED_MODEL_DIR = os.path.join(BASE_DIR, "Pre-trained Model v2")
DEFAULT_PLOTS_DIR = os.path.join(BASE_DIR, "plots")
DEFAULT_HOLIDAYS = os.path.join(BASE_DIR, "data", "holidays.csv")
MODEL_FILE = "pyarc_v2_model.joblib"
OPTIONAL_COLUMNS = ["Power", "HDD", "CDD"]
COLORS = ["#1F4E9C", "#E8833A", "#0A988A"]
N_JOBS = max(1, (os.cpu_count() or 2) - 1)


def _find_csv(folder, name):
    #Lorenzo Giannuzzo: a file can be given plain or gzip-compressed
    for candidate in (name, name + ".gz"):
        path = os.path.join(folder, candidate)
        if os.path.exists(path):
            return path
    raise FileNotFoundError(f"'{name}' not found in '{folder}'.")


# ---------------------------------------------------------------------------
# Calendar and ToU bands
# ---------------------------------------------------------------------------

def load_holidays(path=DEFAULT_HOLIDAYS):
    if path is None or not os.path.exists(path):
        return set()
    df = pd.read_csv(path)
    return set(pd.to_datetime(df["Date"]).dt.date)


def day_type_index(dates, holidays):
    #Lorenzo Giannuzzo: 0 = weekday, 1 = Saturday, 2 = Sunday or public holiday
    dates = pd.to_datetime(pd.Series(dates))
    weekday = dates.dt.weekday.to_numpy()
    is_holiday = dates.dt.date.isin(holidays).to_numpy()
    idx = np.zeros(len(dates), dtype=int)
    idx[weekday == 5] = 1
    idx[(weekday == 6) | is_holiday] = 2
    return idx


class ToUMap:
    """Hour-to-band mapping, optionally different for each day type."""

    def __init__(self, df):
        df = df.copy()
        df.columns = [c.strip() for c in df.columns]
        if not {"Hour", "ToU"}.issubset(df.columns):
            raise ValueError("The ToU file must contain the columns 'Hour' and 'ToU'.")
        df["ToU"] = df["ToU"].astype(str).str.strip()
        self.bands = sorted(df["ToU"].unique())
        self.has_day_type = "DayType" in df.columns
        self.table = np.zeros((3, 24), dtype=int)
        if self.has_day_type:
            df["DayType"] = df["DayType"].astype(str).str.strip()
            unknown = set(df["DayType"]) - set(DAY_TYPES)
            if unknown:
                raise ValueError(f"Unknown DayType values in the ToU file: {sorted(unknown)}; "
                                 f"allowed values are {DAY_TYPES}.")
            for d, name in enumerate(DAY_TYPES):
                sub = df[df["DayType"] == name].set_index("Hour")["ToU"]
                if sorted(sub.index) != list(range(24)):
                    raise ValueError(f"The ToU file must map hours 0-23 for DayType '{name}'.")
                self.table[d] = [self.bands.index(sub[h]) for h in range(24)]
        else:
            sub = df.set_index("Hour")["ToU"]
            if sorted(sub.index) != list(range(24)):
                raise ValueError("The ToU file must map every hour from 0 to 23.")
            self.table[:] = [self.bands.index(sub[h]) for h in range(24)]

    def masks(self):
        #Lorenzo Giannuzzo: boolean array (band, day type, hour)
        return np.stack([self.table == b for b in range(len(self.bands))])

    def describe(self):
        return {"bands": self.bands, "table": self.table.tolist(), "has_day_type": self.has_day_type}


def month_calendar(year, month, holidays):
    dates = pd.date_range(f"{int(year)}-{int(month):02d}-01", periods=pd.Period(
        f"{int(year)}-{int(month):02d}").days_in_month, freq="D")
    return dates, day_type_index(dates, holidays)


def band_hours(year, month, tou, holidays):
    _, dt = month_calendar(year, month, holidays)
    counts = np.bincount(dt, minlength=3)
    return (tou.masks().sum(axis=2) * counts[None, :]).sum(axis=1)


# ---------------------------------------------------------------------------
# Training data: preprocessing, shapes and bills
# ---------------------------------------------------------------------------

def preprocess_hourly(df, min_day_coverage=0.8):
    required = ["User", "Year", "Month", "Day", "Hour", "Consumption"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in the training data: {missing}")
    df = df[required].copy()
    df["Consumption"] = pd.to_numeric(df["Consumption"], errors="coerce")
    df.loc[df["Consumption"] < 0, "Consumption"] = np.nan
    df["date"] = pd.to_datetime(df[["Year", "Month", "Day"]].rename(columns=str.lower), errors="coerce")
    df = df.dropna(subset=["date"])

    #Lorenzo Giannuzzo: one row per user and day, one column per hour
    wide = df.pivot_table(index=["User", "date"], columns="Hour", values="Consumption", aggfunc="mean")
    wide = wide.reindex(columns=range(24))

    #Lorenzo Giannuzzo: gaps of up to three hours are interpolated along the time axis of
    # each user, longer gaps leave the day incomplete and the day is discarded
    try:
        stacked = wide.stack(future_stack=True)
    except TypeError:
        stacked = wide.stack(dropna=False)
    stacked = stacked.groupby(level="User", group_keys=False).apply(
        lambda s: s.interpolate(limit=3, limit_area="inside"))
    wide = stacked.unstack("Hour").reindex(columns=range(24))
    wide = wide.dropna()

    days = wide.reset_index()
    days["Year"] = days["date"].dt.year
    days["Month"] = days["date"].dt.month

    #Lorenzo Giannuzzo: a month enters the training only if most of its days are complete
    # and its energy is positive
    n_days = days.groupby(["User", "Year", "Month"])["date"].transform("count")
    days_in_month = days["date"].dt.days_in_month
    days = days[n_days >= min_day_coverage * days_in_month]
    energy = days[list(range(24))].sum(axis=1).groupby([days["User"], days["Year"], days["Month"]]).transform("sum")
    days = days[energy > 0].reset_index(drop=True)
    return days


def monthly_shapes(days, holidays):
    """Typical day per day type, normalized on its daily energy, and daily energy ratios."""
    hours = list(range(24))
    days = days.copy()
    days["dt"] = day_type_index(days["date"], holidays)
    mean_curves = days.groupby(["User", "Year", "Month", "dt"])[hours].mean()
    keys = days[["User", "Year", "Month"]].drop_duplicates().reset_index(drop=True)

    full_index = pd.MultiIndex.from_tuples(
        [(u, y, m, d) for u, y, m in keys.itertuples(index=False) for d in range(3)],
        names=["User", "Year", "Month", "dt"])
    curves = mean_curves.reindex(full_index).to_numpy().reshape(len(keys), 3, 24)

    #Lorenzo Giannuzzo: a day type missing from a month takes the mean curve of the others
    month_mean = np.nanmean(curves, axis=1, keepdims=True)
    curves = np.where(np.isnan(curves), np.broadcast_to(month_mean, curves.shape), curves)

    daily = curves.sum(axis=2)
    counts = days.groupby(["User", "Year", "Month", "dt"]).size().reindex(full_index, fill_value=0) \
        .to_numpy().reshape(len(keys), 3)
    mean_daily = (daily * counts).sum(axis=1) / counts.sum(axis=1)
    ratios = daily / mean_daily[:, None]
    with np.errstate(invalid="ignore", divide="ignore"):
        shapes = curves / daily[:, :, None]
    shapes = np.where(np.isfinite(shapes), shapes, 1.0 / 24.0)
    ratios = np.where(np.isfinite(ratios), ratios, 1.0)
    return keys, shapes, ratios


def bills_from_days(days, tou, holidays):
    """Monthly energy per band, computed on the same calendar used in reconstruction."""
    hours = list(range(24))
    x = days[hours].to_numpy()
    dt = day_type_index(days["date"], holidays)
    masks = tou.masks()
    out = days[["User", "Year", "Month"]].copy()
    for b, band in enumerate(tou.bands):
        out[band] = (x * masks[b][dt]).sum(axis=1)
    bills = out.groupby(["User", "Year", "Month"], as_index=False)[tou.bands].sum()

    #Lorenzo Giannuzzo: months with a few missing days are scaled to the full month
    n_valid = days.groupby(["User", "Year", "Month"]).size().reset_index(name="n")
    bills = bills.merge(n_valid, on=["User", "Year", "Month"])
    days_in_month = pd.to_datetime(dict(year=bills["Year"], month=bills["Month"], day=1)).dt.days_in_month
    bills[tou.bands] = bills[tou.bands].mul(days_in_month / bills["n"], axis=0)
    return bills.drop(columns="n")


# ---------------------------------------------------------------------------
# Features from bills
# ---------------------------------------------------------------------------

def build_features(bills, tou, holidays):
    bands = tou.bands
    df = bills.copy().reset_index(drop=True)
    total = df[bands].sum(axis=1)
    days_in_month = pd.to_datetime(dict(year=df["Year"], month=df["Month"], day=1)).dt.days_in_month
    hours_per_band = np.vstack([band_hours(y, m, tou, holidays) for y, m in zip(df["Year"], df["Month"])])

    feats = pd.DataFrame(index=df.index)
    for b, band in enumerate(bands):
        feats[f"share_{band}"] = df[band] / total
        #Lorenzo Giannuzzo: energy per hour of the band relative to the mean energy per hour,
        # which is independent of how many hours the band has in the month
        with np.errstate(invalid="ignore", divide="ignore"):
            feats[f"intensity_{band}"] = (df[band] / hours_per_band[:, b]) / (total / (24 * days_in_month))
    daily = total / days_in_month
    feats["log_daily_energy"] = np.log(daily.clip(lower=1e-6))
    feats["month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
    feats["month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)

    #Lorenzo Giannuzzo: features over all the bills of the user, which describe the seasonal
    # behavior (cooling in summer, electric heating in winter) and the yearly band split
    tmp = pd.DataFrame({"User": df["User"], "Month": df["Month"], "daily": daily})
    user_mean = tmp.groupby("User")["daily"].transform("mean")
    feats["relative_month_energy"] = daily / user_mean
    summer = tmp[tmp["Month"].isin([6, 7, 8])].groupby("User")["daily"].mean()
    winter = tmp[tmp["Month"].isin([12, 1, 2])].groupby("User")["daily"].mean()
    season = np.log((summer / winter).clip(lower=1e-3))
    feats["log_summer_winter_ratio"] = df["User"].map(season).fillna(0.0).to_numpy()
    yearly = df.groupby("User")[bands].transform("sum")
    yearly_total = yearly.sum(axis=1)
    for band in bands:
        feats[f"yearly_share_{band}"] = yearly[band] / yearly_total

    for col in OPTIONAL_COLUMNS:
        if col in df.columns:
            values = pd.to_numeric(df[col], errors="coerce")
            if col == "Power":
                feats["log_power"] = np.log(values.clip(lower=1e-3))
                feats["utilization"] = daily / (values * 24)
            else:
                feats[col] = values

    feats = feats.replace([np.inf, -np.inf], np.nan)
    return feats


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------

def _elbow(k_values, inertia):
    k = np.asarray(k_values, dtype=float)
    y = np.asarray(inertia, dtype=float)
    kn = (k - k[0]) / (k[-1] - k[0])
    yn = (y - y.min()) / (y.max() - y.min()) if y.max() > y.min() else np.zeros_like(y)
    return int(k_values[int(np.argmax(np.abs(yn - (1.0 - kn))))])


def cluster_shapes(shapes, ratios, plots_dir=DEFAULT_PLOTS_DIR, k_range=(4, 8), seed=42):
    #Lorenzo Giannuzzo: clustering on the energy-normalized shapes of the three day types,
    # plus the daily energy ratios between day types
    x = np.hstack([shapes.reshape(len(shapes), -1) * 24.0, ratios])
    k_values = list(range(k_range[0], k_range[1] + 1))
    dbi, sil, inertia, labels_by_k = [], [], [], {}
    sample = min(len(x), 5000)
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=20, random_state=seed)
        labels = km.fit_predict(x)
        labels_by_k[k] = (km, labels)
        dbi.append(davies_bouldin_score(x, labels))
        sil.append(silhouette_score(x, labels, sample_size=sample, random_state=seed))
        inertia.append(km.inertia_)

    choice = {
        "Davies-Bouldin": k_values[int(np.argmin(dbi))],
        "Silhouette": k_values[int(np.argmax(sil))],
        "Elbow": _elbow(k_values, inertia),
    }
    votes = pd.Series(list(choice.values())).value_counts()
    best = votes[votes == votes.max()].index
    k_opt = choice["Silhouette"] if len(best) > 1 else int(best[0])
    print(f"   Votes: {choice} -> {k_opt} clusters")

    _plot_cluster_scores(k_values, dbi, sil, inertia, plots_dir)
    _, labels = labels_by_k[k_opt]
    cent_shapes = np.stack([shapes[labels == c].mean(axis=0) for c in range(k_opt)])
    cent_shapes = cent_shapes / cent_shapes.sum(axis=2, keepdims=True)
    cent_ratios = np.stack([ratios[labels == c].mean(axis=0) for c in range(k_opt)])
    sizes = np.bincount(labels, minlength=k_opt)
    return labels, cent_shapes, cent_ratios, sizes


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train(mode="regression", train_dir=DEFAULT_TRAIN_DIR, model_dir=DEFAULT_MODEL_DIR,
          plots_dir=DEFAULT_PLOTS_DIR, holidays_path=DEFAULT_HOLIDAYS, n_estimators=100,
          min_samples_leaf=20, seed=42):
    """Train a v2 model ('regression' or 'clustering') and save it in model_dir.

    n_estimators and min_samples_leaf control the size of the Random Forest: the defaults
    keep a regression model around ten megabytes, while more trees and smaller leaves
    (e.g., 300 and 5) give slightly lower errors at the cost of much larger files.
    """
    if mode not in ("clustering", "regression"):
        raise ValueError("mode must be 'clustering' or 'regression'")
    t0 = time.time()
    holidays = load_holidays(holidays_path)

    print("\n---------------------------------------------------\n ~ Loading training data...")
    data = pd.read_csv(_find_csv(train_dir, "train_data.csv"))
    tou = ToUMap(pd.read_csv(_find_csv(train_dir, "train_tou.csv")))
    print(f"   Bands: {tou.bands}; day types in ToU file: {'yes' if tou.has_day_type else 'no'}; "
          f"holidays loaded: {len(holidays)}")

    print(" ~ Preprocessing hourly data...")
    days = preprocess_hourly(data)
    print(f"   {days['User'].nunique()} users, {len(days)} complete days")

    print(" ~ Computing monthly shapes and bills...")
    keys, shapes, ratios = monthly_shapes(days, holidays)
    bills = bills_from_days(days, tou, holidays)
    info_path = os.path.join(train_dir, "train_info.csv")
    if os.path.exists(info_path):
        info = pd.read_csv(info_path)
        on = [c for c in ["User", "Year", "Month"] if c in info.columns]
        bills = bills.merge(info, on=on, how="left")
        print(f"   Optional information merged on {on}: "
              f"{[c for c in OPTIONAL_COLUMNS if c in info.columns]}")
    bills = keys.merge(bills, on=["User", "Year", "Month"], how="left")

    feats = build_features(bills, tou, holidays)
    medians = feats.median()
    feats = feats.fillna(medians)
    groups = keys["User"].to_numpy()

    #Lorenzo Giannuzzo: the holidays used in training are stored with the model, so that a
    # shared model can be used even when no holidays file is given
    model_info = {"version": 2, "mode": mode, "tou": tou.describe(),
                  "holidays": sorted(d.isoformat() for d in holidays),
                  "feature_names": list(feats.columns), "feature_medians": medians.to_dict(),
                  "optional_columns": [c for c in OPTIONAL_COLUMNS if c in bills.columns]}

    #Lorenzo Giannuzzo: validation on users never seen in training, since months of the
    # same user are strongly correlated and a random split would overestimate the score
    split = GroupShuffleSplit(n_splits=1, test_size=0.3, random_state=seed)
    tr, te = next(split.split(feats, groups=groups))

    if mode == "clustering":
        print(" ~ Clustering monthly shapes...")
        labels, cent_shapes, cent_ratios, sizes = cluster_shapes(shapes, ratios, plots_dir, seed=seed)
        print(f"   Cluster sizes: {sizes.tolist()}")
        _plot_centroids(cent_shapes, plots_dir)

        print(" ~ Training Random Forest classifier...")
        grid = GridSearchCV(
            RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=N_JOBS),
            param_grid={"min_samples_leaf": [1, 5, 20], "max_features": ["sqrt", 0.5]},
            cv=GroupKFold(n_splits=3), scoring="accuracy", n_jobs=1)
        grid.fit(feats.iloc[tr], labels[tr], groups=groups[tr])
        acc_train = grid.score(feats.iloc[tr], labels[tr])
        acc_test = grid.score(feats.iloc[te], labels[te])
        print(f"   Best parameters: {grid.best_params_}")
        print(f"   Accuracy on training users (%): {100 * acc_train:.2f}")
        print(f"   Accuracy on held-out users (%): {100 * acc_test:.2f}")

        model = RandomForestClassifier(n_estimators=n_estimators, random_state=seed, n_jobs=N_JOBS,
                                       **grid.best_params_).fit(feats, labels)
        model_info.update({"model": model, "centroid_shapes": cent_shapes, "centroid_ratios": cent_ratios,
                           "metrics": {"accuracy_train": acc_train, "accuracy_heldout": acc_test,
                                       "n_clusters": len(sizes), "best_params": grid.best_params_}})
        _export_centroids(cent_shapes, cent_ratios, model_dir)
    else:
        print(" ~ Training Random Forest regressor on the profile shapes...")
        target = np.hstack([shapes.reshape(len(shapes), -1), ratios])
        reg = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, max_features=0.5,
                                    random_state=seed, n_jobs=N_JOBS)
        reg.fit(feats.iloc[tr], target[tr])
        pred_shapes, _ = _split_regression(reg.predict(feats.iloc[te]))
        nmae = np.abs(pred_shapes - shapes[te]).mean() / shapes[te].mean()
        print(f"   Shape NMAE on held-out users (%): {100 * nmae:.2f}")
        model = RandomForestRegressor(n_estimators=n_estimators, min_samples_leaf=min_samples_leaf, max_features=0.5,
                                      random_state=seed, n_jobs=N_JOBS).fit(feats, target)
        model_info.update({"model": model, "metrics": {"shape_nmae_heldout": nmae}})

    _plot_feature_importance(model, list(feats.columns), plots_dir)
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, MODEL_FILE)
    joblib.dump(model_info, model_path, compress=3)
    with open(os.path.join(model_dir, "metrics.txt"), "w") as f:
        f.write(f"mode: {mode}\nn_estimators: {n_estimators}\nmin_samples_leaf: {min_samples_leaf}\n")
        for k, v in model_info["metrics"].items():
            f.write(f"{k}: {v}\n")
    print(f"\n Model saved to {model_path}")
    print(f" Training time: {time.time() - t0:.1f} s")
    return model_info


def _split_regression(pred):
    shapes = np.clip(pred[:, :72], 0, None).reshape(len(pred), 3, 24)
    sums = shapes.sum(axis=2, keepdims=True)
    shapes = np.where(sums > 0, shapes / np.where(sums > 0, sums, 1), 1.0 / 24.0)
    ratios = np.clip(pred[:, 72:], 1e-3, None)
    return shapes, ratios


# ---------------------------------------------------------------------------
# Reconstruction
# ---------------------------------------------------------------------------

def reconstruct(input_dir=DEFAULT_INPUT_DIR, model_dir=DEFAULT_MODEL_DIR, output_dir=DEFAULT_OUTPUT_DIR,
                plots_dir=DEFAULT_PLOTS_DIR, holidays_path=DEFAULT_HOLIDAYS):
    """Reconstruct hourly profiles from the monthly bills in input_dir with the model in model_dir."""
    model_path = os.path.join(model_dir, MODEL_FILE)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No v2 model found in '{model_dir}': train one first.")
    t0 = time.time()
    info = joblib.load(model_path)
    holidays = load_holidays(holidays_path)
    if not holidays and info.get("holidays"):
        holidays = set(pd.to_datetime(pd.Series(info["holidays"])).dt.date)
        print(f"   No holidays file found: using the {len(holidays)} holidays stored with the model.")

    print("\n---------------------------------------------------\n ~ Loading bills and ToU file...")
    bills = pd.read_csv(_find_csv(input_dir, "data.csv"))
    tou = ToUMap(pd.read_csv(_find_csv(input_dir, "tou.csv")))
    if tou.describe() != info["tou"]:
        print("   Warning: the ToU file differs from the one used in training.")
    missing = [b for b in tou.bands if b not in bills.columns]
    if missing:
        raise ValueError(f"Bands missing in data.csv: {missing}")
    missing_opt = [c for c in info["optional_columns"] if c not in bills.columns]
    if missing_opt:
        raise ValueError(f"The model was trained with {missing_opt}: add these columns to data.csv.")

    bills = bills.copy()
    bills[tou.bands] = bills[tou.bands].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    total = bills[tou.bands].sum(axis=1)
    active = bills[total > 0].reset_index(drop=True)

    print(" ~ Predicting profile shapes...")
    feats = build_features(active, tou, holidays)
    feats = feats.reindex(columns=info["feature_names"]).fillna(pd.Series(info["feature_medians"]))
    if info["mode"] == "clustering":
        #Lorenzo Giannuzzo: soft assignment, i.e. the expected daily curves weighted with the
        # probability of every cluster
        proba = info["model"].predict_proba(feats)
        curves = np.einsum("nk,kdh->ndh", proba,
                           info["centroid_shapes"] * info["centroid_ratios"][:, :, None])
    else:
        shapes, ratios = _split_regression(info["model"].predict(feats))
        curves = shapes * ratios[:, :, None]

    print(" ~ Rescaling on the energy of every band...")
    masks = tou.masks()
    rows = []
    for i, r in active.iterrows():
        dates, dt = month_calendar(r["Year"], r["Month"], holidays)
        unscaled = curves[i][dt]
        band_of = tou.table[dt]
        profile = np.zeros_like(unscaled)
        for b, band in enumerate(tou.bands):
            sel = band_of == b
            energy = float(r[band])
            if not sel.any() or energy <= 0:
                continue
            base = unscaled[sel].sum()
            #Lorenzo Giannuzzo: each band is scaled to return exactly the billed energy; a band
            # with no predicted energy receives the billed energy uniformly
            profile[sel] = unscaled[sel] * energy / base if base > 0 else energy / sel.sum()
        rows.append(pd.DataFrame({
            "User": r["User"], "Year": int(r["Year"]), "Month": int(r["Month"]),
            "Day": np.repeat(dates.day.to_numpy(), 24), "Hour": np.tile(np.arange(24), len(dates)),
            "Consumption": profile.reshape(-1)}))
    profiles = pd.concat(rows, ignore_index=True)

    hourly = profiles.groupby(["Year", "Month", "Day", "Hour"], as_index=False)["Consumption"].sum() \
        .rename(columns={"Consumption": "Aggregate load"})
    typical = hourly.groupby(["Year", "Month", "Hour"], as_index=False)["Aggregate load"].mean()

    os.makedirs(output_dir, exist_ok=True)
    profiles.to_csv(os.path.join(output_dir, "Reconstructed Profiles.csv"), index=False)
    hourly.to_csv(os.path.join(output_dir, "Aggregated Hourly Data.csv"), index=False)
    typical.to_csv(os.path.join(output_dir, "Aggregated Data.csv"), index=False)
    _plot_typical_aggregate(typical, plots_dir)

    skipped = int((total <= 0).sum())
    print(f"   {active['User'].nunique()} users, {len(active)} bills reconstructed"
          + (f", {skipped} bills with zero energy skipped" if skipped else ""))
    print(f" Reconstruction time: {time.time() - t0:.1f} s")
    return profiles


# ---------------------------------------------------------------------------
# Exports and plots
# ---------------------------------------------------------------------------

def _export_centroids(cent_shapes, cent_ratios, model_dir):
    rows = []
    for c in range(len(cent_shapes)):
        for d, name in enumerate(DAY_TYPES):
            for h in range(24):
                rows.append({"Cluster": c + 1, "DayType": name, "Hour": h,
                             "Shape": cent_shapes[c, d, h], "DailyEnergyRatio": cent_ratios[c, d]})
    os.makedirs(model_dir, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(model_dir, "centroids.csv"), index=False)


def _save(fig, plots_dir, name):
    os.makedirs(plots_dir, exist_ok=True)
    fig.savefig(os.path.join(plots_dir, name), dpi=200)
    plt.close(fig)


def _top_legend(fig, ax):
    handles, labels = ax.get_legend_handles_labels()
    leg = fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=True,
                     bbox_to_anchor=(0.5, 1.0))
    leg.get_frame().set_edgecolor("black")


def _plot_cluster_scores(k_values, dbi, sil, inertia, plots_dir):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, y, label in zip(axes, [dbi, sil, inertia],
                            ["Davies-Bouldin Index [-]", "Silhouette Score [-]", "Inertia [-]"]):
        ax.plot(k_values, y, marker="o", color=COLORS[0])
        ax.set_xlabel("Number Of Clusters [-]")
        ax.set_ylabel(label)
        ax.set_xticks(k_values)
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, plots_dir, "v2_Cluster_Selection.png")


def _plot_centroids(cent_shapes, plots_dir):
    k = len(cent_shapes)
    ncol = min(4, k)
    nrow = int(np.ceil(k / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3.2 * nrow), sharex=True, sharey=True,
                             squeeze=False)
    for c, ax in enumerate(axes.flat):
        if c >= k:
            ax.axis("off")
            continue
        for d, name in enumerate(DAY_TYPES):
            ax.plot(range(24), cent_shapes[c, d], color=COLORS[d], lw=2, label=name)
        ax.set_title(f"Cluster {c + 1}")
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.grid(True, alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("Hour [h]")
    for ax in axes[:, 0]:
        ax.set_ylabel("Share Of Daily Energy [-]")
    _top_legend(fig, axes.flat[0])
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    _save(fig, plots_dir, "v2_Cluster_Centroids.png")


def _feature_label(name):
    #Lorenzo Giannuzzo: readable labels for the plots, with the band names kept as they are
    fixed = {"log_daily_energy": "Daily Energy (Log)", "month_sin": "Month (Sine)", "month_cos": "Month (Cosine)",
             "relative_month_energy": "Month Energy / Yearly Mean", "log_summer_winter_ratio":
             "Summer / Winter Energy (Log)", "log_power": "Contractual Power (Log)",
             "utilization": "Power Utilization", "HDD": "Heating Degree Days", "CDD": "Cooling Degree Days"}
    if name in fixed:
        return fixed[name]
    for prefix, label in (("yearly_share_", "Yearly Share"), ("share_", "Monthly Share"),
                          ("intensity_", "Hourly Intensity")):
        if name.startswith(prefix):
            return f"{label} {name[len(prefix):]}"
    return name


def _plot_feature_importance(model, names, plots_dir):
    imp = pd.Series(model.feature_importances_, index=[_feature_label(n) for n in names]).sort_values().tail(20)
    fig, ax = plt.subplots(figsize=(9, 0.35 * len(imp) + 1.5))
    ax.barh(imp.index, imp.values, color=COLORS[0])
    ax.set_xlabel("Feature Importance [-]")
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    _save(fig, plots_dir, "v2_Feature_Importance.png")


def _plot_typical_aggregate(typical, plots_dir):
    months = typical[["Year", "Month"]].drop_duplicates().values.tolist()
    ncol = 4
    nrow = int(np.ceil(len(months) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), sharex=True, sharey=True,
                             squeeze=False)
    names = ["January", "February", "March", "April", "May", "June", "July", "August",
             "September", "October", "November", "December"]
    for ax, (y, m) in zip(axes.flat, months):
        d = typical[(typical["Year"] == y) & (typical["Month"] == m)]
        ax.plot(d["Hour"], d["Aggregate load"], color=COLORS[0], lw=2)
        ax.set_title(f"{names[int(m) - 1]} {int(y)}")
        ax.set_xticks([0, 6, 12, 18, 23])
        ax.grid(True, alpha=0.3)
    for ax in axes.flat[len(months):]:
        ax.axis("off")
    for ax in axes[-1]:
        ax.set_xlabel("Hour [h]")
    for ax in axes[:, 0]:
        ax.set_ylabel("Aggregate Load [kWh]")
    fig.tight_layout()
    _save(fig, plots_dir, "v2_Aggregate_Load_Profiles.png")
