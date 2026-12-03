# Italian synthetic example (PyARC v2)

This example shows the complete v2 workflow on synthetic hourly profiles of Italian residential users, billed with the three ARERA Time-of-Use bands (F1, F2, F3). The profiles are synthetic and are provided only as example data.

## Content

| Path | Description |
|---|---|
| `train/train_data.csv.gz` | Hourly consumption of 400 training users for 2025 (`User, Year, Month, Day, Hour, Consumption`, in kWh) |
| `train/train_tou.csv` | ARERA bands per day type (`Hour, ToU, DayType`) |
| `test/data.csv` | Monthly F1, F2 and F3 bills of 100 other users, never seen in training (`User, Year, Month, F1, F2, F3`, in kWh) |
| `test/tou.csv` | Same ToU file used in training |
| `test/true_aggregate.csv` | True aggregate typical day of each month of the 100 test users, used only for the comparison |
| `holidays.csv` | Italian national holidays for 2025 and 2026 |
| `run_example.py` | Runs training, reconstruction and comparison |

ARERA bands used in the ToU file:

| Band | Weekdays | Saturdays | Sundays and holidays |
|---|---|---|---|
| F1 | 08:00-19:00 | none | none |
| F2 | 07:00-08:00 and 19:00-23:00 | 07:00-23:00 | none |
| F3 | 23:00-07:00 | 23:00-07:00 | all day |

## How to run

From the root of the repository:

```
python examples/italy_synthetic/run_example.py
```

The default model is the shape regression; the clustering model can be run with `--mode clustering`. All results are written in `examples/italy_synthetic/output/`:

- `model/`: trained model, metrics and, for the clustering model, the centroids;
- `Reconstructed Profiles.csv`: hourly profile of every test user over the whole year;
- `Aggregated Hourly Data.csv` and `Aggregated Data.csv`: aggregate profile, hour by hour and as typical day of each month;
- `Reconstruction Metrics.csv`: comparison with the true aggregate;
- `plots/`: figures, including `Reconstruction_vs_True.png`.

## Expected results

| Method | NMAE of the daily shape | NRMSE of the daily shape | Reconstructed / true energy |
|---|---|---|---|
| Legacy (retrained on the same 400 users) | 16.8% | 21.2% | 2.42 |
| v2, clustering with soft assignment | 4.8% | 5.8% | 1.00 |
| v2, shape regression | 3.5% | 4.3% | 1.00 |

Values are averages over the 12 months, obtained with the default model settings (100 trees, at least 20 monthly profiles per leaf). Small differences can occur across operating systems and library versions. The shape regression model trained in this example is the same as the pre-trained v2 model in `Pre-trained Model v2`.
