# MovieLens rating experiment

This project predicts MovieLens 1M ratings and compares three models on one per-user 80/20 split. The paper baseline blends demographic nearest neighbors with SVD. The two course methods are demographic-enhanced Spark ALS and demographic-enhanced user-user LSH.

The baseline follows Yuri Ariyanto, Triyanna Widiyaningtyas, Ilham Saifudin, Wiwik Suharso, Wahyu Caesarendra, and Adinda S. Leviona, "Demographic-Enhanced Collaborative Filtering: Improving Accuracy and Diversity in MovieLens-Based Recommender Systems," in the 2025 9th International Conference on Electrical, Electronics and Information Engineering (ICEEIE), Mataram, Indonesia, 2–3 September 2025. https://doi.org/10.1109/iceeie66203.2025.11251921

The paper does not state the relevance cutoff or the recommendation list length. The numbers below use the settings in `config/config.yml`, so they are not a direct reproduction of the paper's table.

## Models

ALS learns a rating from the rating history, then adds a correction from the user's age group, gender, occupation, and zip region. LSH builds one normalized vector per user from that user's training ratings and the same demographic fields. Neighbors come from in-memory bucketed random projection. A few tables of random projections put users in buckets, distance is computed only for users who share a bucket, and the nearest 20 are kept. A missing rating is the distance-weighted average of those neighbors' ratings, then the user mean, clipped to the rating range. The paper baseline finds exact nearest neighbors on the demographic vectors and blends that neighbor mean with SVD.

Spark loads the MovieLens 1M files, joins them, splits them, and fits ALS. The LSH bucket search runs in memory in Python. Parquet files are written through Python. Spark's built-in writer needs the Hadoop winutils program, and that program is not part of this setup.

## Setup

The MovieLens files are not included in this repository. GroupLens publishes MovieLens 1M at https://grouplens.org/datasets/movielens/1m/ and the zip at https://files.grouplens.org/datasets/movielens/ml-1m.zip. MovieLens 32M is at https://grouplens.org/datasets/movielens/32m/ and the zip at https://files.grouplens.org/datasets/movielens/ml-32m.zip.

When the files are missing and `download.auto_download` is true, `recsys.main` downloads and unpacks the 1M zip into `data/ml-1m/`. `recsys.speed_main` downloads and unpacks the 32M zip into `data/ml-32m/`. The 1M zip is about 6 MB. The 32M zip is about 240 MB. Unpacking puts `ratings.dat`, `users.dat`, and `movies.dat` at `data/ml-1m/ml-1m/`, and `ratings.csv` at `data/ml-32m/ml-32m/`. Files that are already present are left as they are. The download verifies the site certificate. If that fails, the message names the folder where the zip should be unpacked by hand. Set `auto_download` to false in `config/config.yml` to place the files yourself. The zip addresses are `download.movielens_1m_url` and `download.movielens_32m_url` in that same file.

Spark requires Java 11. Copy `.env.example` to `.env` in the project root before the first run. `.env.example` sets the Spark driver to 4g. The runs reported below used 8g on a Windows 10 machine with about 20 GB of RAM, because the 32M ratings are collected onto the driver and the accuracy run fits the models on the full 1M file. Set `SPARK_DRIVER_MEMORY=8g` in `.env` on a machine of that size. A smaller machine can keep 4g. The 32M read may then fail for lack of memory.

Create the virtual environment with Python 3.11 from the project root. Current PySpark does not support Python 3.7. On the machine used for these runs, the `python` command is an older Anaconda 3.7 install, so the commands below use the Windows Python launcher.

```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m recsys.main
```

The package is named `recsys`, so these commands work whatever the repository folder is called. Paths, the split seed, model settings, and the metric cutoff are in `config/config.yml`. `SPARK_MASTER` and `SPARK_DRIVER_MEMORY` come from `.env`. The process loads one frozen config object at startup, and a second assignment is rejected.

Joined tables, the split, and the shared candidate lists are written under `data/working/`. Delete `data/working` when the split should be rebuilt. Delete one model's folder under that directory when only that model should be refit. Files that are already present are reused, and a reused model's earlier timing is copied forward when it was stored. The comparison is written to `output/metrics.yml`.

## Metrics

A relevant movie is a held-out rating of 4 or 5. Each user is ranked on those relevant movies plus 100 movies that user did not rate in training. Precision, recall, and F1 use the top 10, averaged over users who have at least one relevant movie. Diversity is the number of distinct movies in those top-10 lists divided by the number of ranked users times 10. RMSE and MAE use every held-out rating.

`neighbor_seconds` is the time spent finding neighbors. For the paper baseline that is exact nearest neighbors on the demographic vectors. For LSH it is the in-memory bucket search after the user vectors are built. ALS does not search neighbors. A fresh ALS fit records 0 for that field. `model_seconds` is the full fit and prediction for that model, including writing the prediction files. A reused prediction file is marked `not_measured` when no earlier duration was stored.

## MovieLens 1M results

All three models were scored on the same split: 6,040 ranked users, 6,009 users with at least one relevant movie, and 196,411 held-out ratings.

| Model | Precision | Recall | F1 | Diversity | RMSE | MAE | Neighbor seconds | Model seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| demographic SVD | 0.364387 | 0.277009 | 0.256914 | 0.034040 | 0.933338 | 0.738754 | 0.224 | 63.345 |
| demographic ALS | 0.423631 | 0.332840 | 0.306323 | 0.036705 | 0.852175 | 0.672932 | not_measured | not_measured |
| demographic LSH | 0.424630 | 0.362792 | 0.320042 | 0.046358 | 1.037286 | 0.813040 | 8.326 | 60.814 |

ALS has the lowest rating error. LSH has the highest precision, recall, F1, and diversity, and the highest rating error. The paper baseline sits between them on the ranking metrics and between them on RMSE. The ALS timings in `output/metrics.yml` are `not_measured` because those predictions were reused from an earlier fit that did not store a duration. The accuracy numbers were computed from the saved predictions. A fresh ALS run records `neighbor_seconds` as 0, because ALS does not search neighbors, and it records `model_seconds` for that fit.

In the 1M run, the LSH neighbor search took 8.326 seconds, and every one of the 6,040 users received 20 neighbors.

## Neighbor-search speed on MovieLens 32M

Neighbor-search speed is a separate run. It does not replace the 1M accuracy comparison. The first speed run downloads MovieLens 32M when `data/ml-32m/ml-32m/ratings.csv` is not already there. MovieLens 32M has ratings and no user details. Spark only reads the ratings file. Both searches then use the same L2-normalized sparse rating vector, with no demographics. The sizes are 5,000, then 20,000, then 50,000 users, then every user in the file. The clock starts after the sample is in memory and covers building the vectors and finding the neighbor pairs. The exact-search time limit is 7200 seconds. `neighbor_recall` is the fraction of that user's exact top 20 neighbors that the bucket search also returned. It is `not_measured` when the exact search does not finish. The bucket width is chosen from the vectors so the average bucket stays near the target in `config/config.yml`.

```
.venv\Scripts\python -m recsys.speed_main
```

The measured times are in `output/neighbor_speed.yml`.

| Users | Exact seconds | Bucket seconds | Neighbor recall |
| ---: | ---: | ---: | ---: |
| 5000 | 1.722 | 5.767 | 0.937 |
| 20000 | 20.316 | 26.547 | 0.581 |
| 50000 | 130.247 | 70.182 | 0.332 |
| 200948 | 2088.872 | 282.850 | 0.103 |

The bucket target is 800 users, with 8 hash tables and 2 projections in each table. At 5,000 users a bucket still holds a large share of the sample, so the exact scan is faster and the bucket search recovers 0.937 of the exact neighbors. At 20,000 users the exact scan is still faster, and recall has fallen to 0.581. At 50,000 users, and again on all 200,948 users, the exact scan still visits every user while the bucket search only compares people who share a bucket. That is where the bucket search becomes faster. On the full file it finished in 282.850 seconds against 2088.872 seconds for the exact search, about 7.4 times faster, and both searches returned 20 neighbors for every user. That speedup comes with a sharp drop in recall. Only 0.103 of the exact neighbors were also returned.

An earlier Spark `BucketedRandomProjectionLSH` join was removed. At 5,000 users it was slower than exact search, and at 20,000 users its shuffle filled the disk before it returned neighbor pairs. That join did not show a speedup on the Windows 10 test machine. Spark still loads the 1M data, splits it, and fits ALS.

