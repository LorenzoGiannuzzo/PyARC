# Pre-trained v2 model: Italian residential users

This folder contains a v2 shape-regression model ready to reconstruct the hourly profiles of Italian residential users from their monthly F1, F2 and F3 bills (menu option 6, or `python PyARC/main.py reconstruct --pretrained`).

| Item | Value |
|---|---|
| Training data | Synthetic hourly profiles of 400 Italian residential users for 2025 (`examples/italy_synthetic/train`), generated from real Italian smart meter data |
| ToU bands | ARERA F1, F2, F3, with separate weekday, Saturday and Sunday/holiday mappings |
| Holidays | Italian national holidays for 2025 and 2026, stored with the model |
| Model | Random Forest regression of the daily shape, 100 trees, at least 20 monthly profiles per leaf |
| Accuracy | 3.5% NMAE and 4.3% NRMSE on the daily shape of the aggregate of 100 users never seen in training (`examples/italy_synthetic/test`) |

To use it, the bills in `data/Input Data/data.csv` must have the columns `User, Year, Month, F1, F2, F3` (in kWh), and `data/Input Data/tou.csv` must contain the ARERA bands with the `DayType` column, as in `examples/italy_synthetic/test/tou.csv`. When `data/holidays.csv` is missing, the holidays stored with the model are used; for years other than 2025 and 2026, add the Italian holidays of those years to `data/holidays.csv`.
