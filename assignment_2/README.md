# DLC Assignment 2: phishing URLs (CNN) and HDFS log anomalies (LSTM/GRU)

## Datasets (not committed), put them in `data/`
- `data/PhiUSIIL_Phishing_URL_Dataset.csv` from https://archive.ics.uci.edu/dataset/967
- `data/Event_traces.csv`, `data/anomaly_label.csv`, `data/HDFS.log_templates.csv`
  from `HDFS_v1.zip` (folder `preprocessed`), https://zenodo.org/records/8196385

## Run order
1. `01_urls_baseline.ipynb`
2. `02_char_cnn.ipynb`
3. `03_redteam.ipynb`
4. `04_hdfs_rnn.ipynb`
5. `05_handover.ipynb`, then `predict.py`

Seed 42 everywhere. Label 1 = phishing / anomaly, 0 = legitimate / normal.
URLs are treated as strings only: never open or resolve them.

## Setup
`sh setup.sh`, then `source .venv/bin/activate` (versions are in `requirements.txt`).

## Scoring new data
```
python predict.py redteam_urls.csv -o outputs/redteam_predictions.csv
python predict.py outputs/hdfs_test_sample.csv -o outputs/hdfs_sample_predictions.csv
```
