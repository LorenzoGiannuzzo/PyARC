
## PyARC - Python Algorithm for Residential load profiles reConstruction (Python 3.12)

Lorenzo Giannuzzo (a,b), Francesco Demetrio Minuto (a,b), Daniele Salvatore Schiera (a,b), Andrea Lanzini (a,b).

_(a) Energy Center Lab, Polytechnic of Turin, via Paolo Borsellino 38/16, 10152, Turin, Italy_ _(b) Department of Energy (DENERG), Polytechnic of Turin, Corso Duca degli Abruzzi 24, 10129, Turin, Italy_

## Overview

PyARC reconstructs the hourly electrical load profiles of residential users starting only from their monthly bills split by Time-of-Use (ToU) band, i.e., the information that is commonly available when smart meter data are not. Hourly profiles are required, for instance, to design Renewable Energy Communities (RECs), where incentives depend on the energy shared hour by hour between producers and consumers.

PyARC learns the relationship between monthly ToU bills and hourly consumption from a training set of hourly measurements, and then applies it to users for whom only the bills are known. Any ToU structure can be used (any number of bands, with any name), and a model can be trained on the data of any country.

Two methods are available:

- **v2 method (recommended).** Each monthly profile is normalized on its energy, weekdays, Saturdays and Sundays/holidays are modeled separately, the profile shape is predicted from features computed on all the bills of the user, and the reconstructed month is rescaled separately in every ToU band, so that it returns exactly the billed energy of each band. The output is the hourly profile of every user over the whole calendar, together with the aggregate profile;
- **Legacy method.** The method described in [2] and in the SoftwareX paper [4]: k-Means clustering of the normalized monthly profiles, with the number of clusters selected through the Davies-Bouldin Index, the Elbow Method and the Silhouette Score, a Random Forest that assigns each monthly bill to a cluster, and a rescaling of the cluster centroid. It is kept unchanged, so that the published results remain reproducible.

## What is new in v2

- Monthly profiles are normalized on their energy instead of their maximum, so that the model learns load shapes rather than load factors;
- The reconstructed month is rescaled separately in every ToU band, so that the energy of each band matches the bill exactly;
- The ToU file accepts an optional `DayType` column, so that bands can differ between weekdays, Saturdays and Sundays/holidays, as in the Italian F1, F2 and F3 bands; public holidays are read from an optional `holidays.csv` file;
- Features are computed on all the bills of a user over the year (seasonal behavior, yearly band split), and the contractual power and the degree days can be added as optional inputs;
- Two models are available: a direct regression of the profile shape (recommended) and a clustering with soft assignment, where the centroids are weighted with the probabilities of the classifier;
- Validation is carried out on users never seen in training;
- Every path can be configured, and PyARC can be run from the command line as well as through the interactive menu;
- A pre-trained v2 model for Italian residential users (ARERA F1, F2 and F3 bands) is included, and any trained model can be shared and reused by pointing PyARC to its folder;
- A complete example on synthetic Italian data and a tool to test any reconstruction against known profiles are included.

On the Italian synthetic example, the v2 method reduces the error on the shape of the aggregate typical day from 16.8% to 3.5% (NMAE) with respect to the legacy method, while returning exactly the billed energy (see **Examples**).

## Installation

PyARC requires Python 3.12. From the root of the repository:

```
pip install -r requirements.txt
```

The library versions in `requirements.txt` are the ones PyARC was developed and tested with.

## Quick start

To run the Italian synthetic example (training, reconstruction and comparison with the true profiles):

```
python examples/italy_synthetic/run_example.py
```

To reconstruct Italian residential users directly with the pre-trained v2 model:

1. Place the monthly F1, F2 and F3 bills in `data/Input Data/data.csv` (format in **Input data**);
2. Copy `examples/italy_synthetic/test/tou.csv` (ARERA bands per day type) to `data/Input Data/tou.csv`;
3. Run `python PyARC/main.py` and select option 6, or run `python PyARC/main.py reconstruct --pretrained`.

To train PyARC on your own data:

1. Place the hourly training data and the ToU file in `data/Input Training Data`;
2. Place the monthly bills and the ToU file in `data/Input Data`;
3. Optionally, place the public holidays in `data/holidays.csv`;
4. Run `python PyARC/main.py`, select option 4 to train a v2 model and then option 5 to reconstruct the profiles.

## How to run

### Interactive menu

Run `python PyARC/main.py` and choose an option:

| Option | Method | Action |
|---|---|---|
| 1 | Legacy | Reconstruct the aggregate profiles with the pre-trained model (London data [1]) |
| 2 | Legacy | Train a new model on the data in `data/Input Training Data` |
| 3 | Legacy | Reconstruct the aggregate profiles with the model trained through option 2 |
| 4 | v2 | Train a new v2 model; the program asks for the model type, shape regression (recommended) or clustering with soft assignment |
| 5 | v2 | Reconstruct the profiles with the model trained through option 4 |
| 6 | v2 | Reconstruct the profiles with the pre-trained v2 model for Italian residential users (ARERA F1, F2 and F3 bands) |

### Command line

The v2 method and the legacy method can also be run without the menu. All folders are optional and default to the ones described in **Directory structure**:

```
python PyARC/main.py train --mode regression --train-dir <folder> --model-dir <folder> --plots-dir <folder> --holidays <file> --n-estimators 100 --min-samples-leaf 20
python PyARC/main.py reconstruct --input-dir <folder> --model-dir <folder> --output-dir <folder> --plots-dir <folder> --holidays <file>
python PyARC/main.py reconstruct --pretrained
python PyARC/main.py legacy pretrained
python PyARC/main.py legacy train
python PyARC/main.py legacy user
```

`--n-estimators` and `--min-samples-leaf` set the size of the Random Forest. The defaults (100 trees, at least 20 monthly profiles per leaf) keep a regression model around 10-15 MB; more trees and smaller leaves give slightly lower errors with much larger files (e.g., 300 trees and 5 profiles per leaf: 3.3% instead of 3.5% NMAE in the Italian example, but over 150 MB).

The same functions can be called from Python:

```python
import sys
sys.path.insert(0, "PyARC")
import pyarc_v2

pyarc_v2.train(mode="regression", train_dir="my_data/train", model_dir="my_model")
pyarc_v2.reconstruct(input_dir="my_data/bills", model_dir="my_model", output_dir="my_results")
```

## Input data

### Training data

Folder `data/Input Training Data`:

- `train_data.csv` (or `train_data.csv.gz`): hourly consumption, in kWh, of the training users:

```
"User","Year","Month","Day","Hour","Consumption"
"MAC000016",2012,1,1,0,0.0275
"MAC000016",2012,1,1,1,0.0735
...
```

where "User" is the user identifier, "Year", "Month" and "Day" identify the day, "Hour" goes from 0 to 23 and refers to the interval from that hour to the next one, and "Consumption" is the energy of the hour in kWh;

- `train_tou.csv`: ToU file, as described below;
- `train_info.csv` (optional, v2 only): additional information on the training users, with the column `User`, optionally `Year` and `Month`, and any of `Power` (contractual power, in kW), `HDD` and `CDD` (monthly heating and cooling degree days). When a model is trained with these columns, the same columns are required in the bills.

### ToU file

The ToU file maps every hour to a band. In its simplest form, the same mapping applies to every day:

```
"Hour","ToU"
0,"F3"
1,"F3"
...
23,"F3"
```

With the optional `DayType` column (v2 only), a different mapping is given for `Weekday`, `Saturday` and `Holiday` (Sundays and public holidays), with 24 rows for each day type:

```
"Hour","ToU","DayType"
0,"F3","Weekday"
...
23,"F3","Weekday"
0,"F3","Saturday"
...
23,"F3","Holiday"
```

The band names are free (e.g., F1, F2, F3, or Peak, Off-peak), but they must match the column names of the bills. When the bills are computed on a calendar that distinguishes the days, as the Italian F1, F2 and F3 bands do, the `DayType` column is required to obtain correct results. The legacy method uses only the weekday rows of a ToU file with the `DayType` column.

### Bills

Folder `data/Input Data`:

- `data.csv`: monthly energy of each band, in kWh, of the users to be reconstructed:

```
User,Year,Month,F1,F2,F3
MAC000016,2012,1,32.27275,42.496,9.63
MAC000016,2012,2,7.841,9.5075,5.58
...
```

with the optional columns `Power`, `HDD` and `CDD` when the model was trained with them;

- `tou.csv`: the same ToU file used in training.

### Public holidays

`data/holidays.csv` (optional, v2 only) lists the public holidays, which are treated as Sundays:

```
Date
2025-01-01
2025-01-06
...
```

Without this file, holidays falling on a weekday are treated as weekdays.

## Output

### v2 method

Training (option 4) writes in `User-trained Model v2`:

- `pyarc_v2_model.joblib`: the trained model (compressed), with the ToU file, the features and the holidays it was trained with;
- `metrics.txt`: the model settings and the validation metrics on users never seen in training (accuracy of the classifier for the clustering model, error on the profile shapes of single users for the regression model);
- `centroids.csv` (clustering model only): the normalized shape of every cluster for each day type, with the ratio between the daily energy of the day type and the mean daily energy of the month.

and in `plots`: `v2_Feature_Importance.png` and, for the clustering model, `v2_Cluster_Selection.png` and `v2_Cluster_Centroids.png`.

Reconstruction (option 5) writes in `data/Output Data`:

- `Reconstructed Profiles.csv`: hourly profile of every user over the calendar of each billed month (`User, Year, Month, Day, Hour, Consumption`, in kWh);
- `Aggregated Hourly Data.csv`: hourly profile of the aggregate of all users (`Year, Month, Day, Hour, Aggregate load`, in kWh);
- `Aggregated Data.csv`: typical day of the aggregate for each month (`Year, Month, Hour, Aggregate load`, in kWh), in the same format as the legacy method;

and in `plots`: `v2_Aggregate_Load_Profiles.png`.

### Legacy method

Training (option 2) writes the Random Forest classifier in `User-trained Model`, the centroids in `data/Centroids/centroid_data.csv`, the accuracy on the training and test sets in `docs/User-trained Model Metrics/User_trained_model_metrics.txt`, and the figures `Cluster_Centroids_Profiles.png`, `Davies-Bouldin Index vs Number of Clusters.png`, `Elbow Method vs Number of Clusters.png`, `Silhouette Score vs Number of Clusters.png`, `Normalized Average Monthly Consumption Profiles.png` and `feature_importance_plot.png` in `plots`.

Reconstruction (options 1 and 3) writes the typical day of the aggregate for each month in `data/Output Data/Aggregated Data.csv` (`Year, Month, Hour, Aggregate load`) and the figure `Aggregate_load_profiles.png` in `plots`.

Since training overwrites `data/Centroids/centroid_data.csv`, which is also read by the pre-trained model, the original file must be restored before using option 1 again after option 2. The legacy method reproduces the shape of the aggregate; its absolute values follow from the rescaling of the centroid on the main ToU band and are not constrained to the billed energy, which the v2 method returns exactly.

## Using and sharing v2 models

A v2 model is a folder containing `pyarc_v2_model.joblib` (and `metrics.txt`, plus `centroids.csv` for the clustering model). Since the model stores the ToU file, the features and the holidays it was trained with, it can be shared simply by sharing its folder, and used by anyone with:

```
python PyARC/main.py reconstruct --model-dir <model folder>
```

The bills to be reconstructed must use the same ToU bands as the training data, and the same optional columns (`Power`, `HDD`, `CDD`) if the model was trained with them; PyARC warns when the ToU file differs from the one used in training. If no holidays file is given, the holidays stored with the model are used.

The pre-trained v2 model in `Pre-trained Model v2` was trained in this way on the 400 training users of the Italian example; its characteristics are described in the README of that folder. Model files are Python objects (joblib), so only models from trusted sources should be loaded.

## Testing a reconstruction

`tools/pyarc_test.py` measures how well PyARC reconstructs users whose hourly profiles are known:

1. `python tools/pyarc_test.py bills --hourly <file or folder>` computes the monthly bills of these users with the ToU file and the holidays given to PyARC, writes them in `data/Input Data/data.csv`, and writes their true aggregate in `data/Output Data/True Aggregated Data.csv`. The hourly profiles can be given as one CSV in the training format, or as a folder with one CSV per user with the columns `timestamp,kWh` (timestamps with a UTC offset, converted to the time zone given with `--tz`, `Europe/Rome` by default);
2. Run the reconstruction (option 3 or 5);
3. `python tools/pyarc_test.py compare` compares the reconstructed and true typical day of each month, and writes `data/Output Data/Reconstruction Metrics.csv` and `plots/Reconstruction_vs_True.png`.

The metrics are the normalized mean absolute error (NMAE) and the normalized root mean square error (NRMSE) of the daily shape, i.e., of the typical day normalized to unit energy, the peak hour, and the ratio between reconstructed and true energy.

## Examples

### Legacy method, London data

The pre-trained model was obtained through option 2, using the data described in [1] (moved from the `Default Training Data` folder to the `Input Training Data` folder and renamed `train_data.csv` and `train_tou.csv`) and the ToU file defined in that folder. The cluster centroids obtained during training are shown in Figure 1.

![Fig_1.png](READme%20Figures%2FFig_1.png)
**Figure 1.** Cluster centroids obtained during the training of the pre-trained model.

The performance of the classifier, evaluated as its ability to assign a user to the correct cluster [2], is reported in Table 1, and the importance of the features is shown in Figure 2.

**Table 1.** Classification performance of the pre-trained model.

| Metric | Value |
|---|---|
| Accuracy (train) | 90.44% |
| Accuracy (test) | 89.37% |

![Fig_2.png](READme%20Figures%2FFig_2.png)
**Figure 2.** Feature importance of the pre-trained model.

The most relevant features are the total monthly consumption, the consumption in the three ToU bands, and the ratios between these values. The aggregate profiles reconstructed through option 1 for a set of users randomly selected from [1] are shown in Figure 3; data for March are missing because of the maintenance of the smart meters [2,3].

![Fig_3.png](READme%20Figures%2FFig_3.png)
**Figure 3.** Aggregate load profiles for each month, reconstructed with the pre-trained model.

Option 3 performs the same steps with a model trained through option 2. Figure 4 shows the aggregate profiles obtained with a user-trained model on slightly modified input data, while Figures 5 and 6 show its feature importance and cluster centroids, which differ from those of the pre-trained model since they are extracted from different data.

![Fig_4.png](READme%20Figures%2FFig_4.png)
**Figure 4.** Aggregate load profiles for each month, reconstructed with the user-trained model.

![Fig_5.png](READme%20Figures%2FFig_5.png)
**Figure 5.** Feature importance of the user-trained model.

![Fig_6.png](READme%20Figures%2FFig_6.png)
**Figure 6.** Cluster centroids obtained during the training of the user-trained model.

### v2 method, Italian synthetic data

The folder `examples/italy_synthetic` contains synthetic hourly profiles of 400 Italian residential users for training, the monthly F1, F2 and F3 bills of 100 other users never seen in training, the ARERA bands for each day type, and the Italian public holidays. The example is run with:

```
python examples/italy_synthetic/run_example.py
```

and writes all its results in `examples/italy_synthetic/output`, without touching the main data folders. The legacy and v2 methods compare as reported in Table 2, where the metrics are averaged over the 12 months of 2025.

**Table 2.** Reconstruction of the aggregate typical day of the 100 test users.

| Method | NMAE of the daily shape | NRMSE of the daily shape | Reconstructed / true energy |
|---|---|---|---|
| Legacy (trained on the same 400 users) | 16.8% | 21.2% | 2.42 |
| v2, clustering with soft assignment | 4.8% | 5.8% | 1.00 |
| v2, shape regression | 3.5% | 4.3% | 1.00 |

The shape regression model obtained in this example is the pre-trained v2 model distributed in `Pre-trained Model v2`. The reconstructed and true daily shapes are compared in Figure 7, while Figure 8 shows the importance of the features.

![Fig_7.png](READme%20Figures%2FFig_7.png)
**Figure 7.** True and reconstructed typical day of the aggregate of the 100 test users, normalized to unit daily energy, with the v2 shape regression.

![Fig_8.png](READme%20Figures%2FFig_8.png)
**Figure 8.** Feature importance of the v2 shape regression in the Italian example.

The reconstruction follows the night minimum, the morning ramp, the daytime plateau and the evening peak in every month, and the energy of each band matches the bills by construction. The most relevant features are the energy per hour of each band relative to the mean energy per hour (Hourly Intensity) and the share of each band in the monthly bill.

## Directory structure

- `PyARC/`: source code;
    - `main.py`: interactive menu and command line;
    - `pyarc_v2.py`: v2 method (training, reconstruction, features, plots);
    - `PyARC.py`: legacy method (training and reconstruction);
    - `data_preparation.py`, `data_preprocessing.py`, `data_normalization.py`, `data_clustering.py`, `data_classification.py`, `get_features.py`, `data_aggregation.py`, `export_data.py`, `plots.py`, `get_file.py`, `get_tou.py`: modules of the legacy method;
- `data/`: input and output data;
    - `Input Training Data/`: training data;
    - `Input Data/`: bills to be reconstructed;
    - `Output Data/`: reconstructed profiles;
    - `Default Training Data/`: London data used to train the pre-trained model [1];
    - `Centroids/`: centroids of the legacy method;
    - `holidays.csv`: optional public holidays;
- `Pre-trained Model/`: pre-trained model of the legacy method (London data);
- `Pre-trained Model v2/`: pre-trained v2 model for Italian residential users;
- `User-trained Model/`: model trained through option 2;
- `User-trained Model v2/`: model trained through option 4;
- `examples/italy_synthetic/`: Italian synthetic example;
- `tools/pyarc_test.py`: test of a reconstruction against known profiles;
- `plots/`: figures;
- `docs/`: metrics of the legacy models.

## How to cite

If you use PyARC, please cite:

Giannuzzo L, Minuto FD, Schiera DS, Lanzini A. PyARC: the Python Algorithm for Residential load profiles reConstruction. SoftwareX 2024. [https://doi.org/10.1016/j.softx.2024.101878](https://doi.org/10.1016/j.softx.2024.101878)

## License

PyARC is distributed under the GNU Lesser General Public License v3.0 (LGPL-3.0).

## References

[1] Schofield JT, Carmichael R, Tindemans SH, Bilton M, Woolf M, Strbac G. Low Carbon London Project: Data from the Dynamic Time-of-Use Electricity Pricing Trial, 2013-2016. [https://doi.org/10.5255/ukda-sn-7857-2](https://doi.org/10.5255/ukda-sn-7857-2)

[2] Giannuzzo L, Minuto FD, Schiera DS, Lanzini A. Reconstructing hourly residential electrical load profiles for renewable energy communities using non-intrusive machine learning techniques. Energy and AI 2024;15:100329. [https://doi.org/10.1016/j.egyai.2023.100329](https://doi.org/10.1016/j.egyai.2023.100329)

[3] Tarmanini C, Sarma N, Gezegin C, Ozgonenel O. Short term load forecasting based on ARIMA and ANN approaches. Energy Reports 2023;9:550-557. [https://doi.org/10.1016/j.egyr.2023.01.060](https://doi.org/10.1016/j.egyr.2023.01.060)

[4] Giannuzzo L, Minuto FD, Schiera DS, Lanzini A. PyARC: the Python Algorithm for Residential load profiles reConstruction. SoftwareX 2024. [https://doi.org/10.1016/j.softx.2024.101878](https://doi.org/10.1016/j.softx.2024.101878)
