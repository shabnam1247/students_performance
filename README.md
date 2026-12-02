# Student Performance Prediction

An end-to-end machine learning project that predicts a student's **average exam score** (math, reading and writing combined) from demographic and background information. The project is organised as a modular pipeline (ingestion → preprocessing → training) and ships with a **Flask web app** for making predictions in the browser.

---

## Table of Contents
- [Overview](#overview)
- [Dataset](#dataset)
- [Project Structure](#project-structure)
- [Workflow](#workflow)
- [Setup & Installation](#setup--installation)
- [Running the Project](#running-the-project)
- [Web App Usage](#web-app-usage)
- [Configuration](#configuration)
- [Tech Stack](#tech-stack)
- [Notes & Possible Improvements](#notes--possible-improvements)

---

## Overview

Given five categorical inputs about a student, the model estimates the student's average score across three exams:

| Input feature | Example values |
|---|---|
| Gender | female, male |
| Race / ethnicity | group A – group E |
| Parental level of education | some high school, high school, some college, associate's, bachelor's, master's |
| Lunch | standard, free/reduced |
| Test preparation course | none, completed |

**Target:** `avg_score` = (math score + reading score + writing score) / 3

**Model:** Linear Regression (scikit-learn)

---

## Dataset

- **Source:** Kaggle – [`spscientist/students-performance-in-exams`](https://www.kaggle.com/datasets/spscientist/students-performance-in-exams)
- **Size:** 1,000 rows, 8 columns
- **Columns:** `gender`, `race/ethnicity`, `parental level of education`, `lunch`, `test preparation course`, `math score`, `reading score`, `writing score`

---

## Project Structure

```
student_performance/
├── app.py                          # Flask web application
├── setup.py                        # Package setup
├── requirements.txt                # Python dependencies
├── config/
│   └── config.yml                  # Paths and settings for every pipeline stage
├── src/
│   ├── components/
│   │   ├── data_ingestion.py       # Download (Kaggle) + extract + load data
│   │   ├── data_preprocessing.py   # One-hot encoding + avg_score target
│   │   └── model_training.py       # Train & save Linear Regression model
│   └── pipelines/
│       ├── data_ingestion_pipelines.py
│       ├── data_preprocessing_pipeline.py
│       └── model_training_pipeline.py
├── data/
│   ├── raw/                        # StudentsPerformance.csv
│   └── processed/                  # processed_data.csv
├── artifacts/
│   ├── download/                   # Downloaded Kaggle zip
│   ├── encoder/onehot.pkl          # Fitted OneHotEncoder
│   └── model/model.pkl             # Trained model
├── research/                       # Exploratory notebooks (1.ipynb, 2.ipynb)
├── templates/index.html            # Web UI
└── static/style.css                # Web UI styling
```

---

## Workflow

The project runs in three stages, each driven by `config/config.yml`.

### 1. Data Ingestion — `src/components/data_ingestion.py`
1. Downloads the dataset from Kaggle using the Kaggle CLI into `artifacts/download/`.
2. Extracts the zip into `data/raw/`.
3. Loads the CSV and prints the first rows, shape and column names.

### 2. Data Preprocessing — `src/components/data_preprocessing.py`
1. Reads `data/raw/StudentsPerformance.csv`.
2. Separates numerical columns (math, reading, writing scores) from categorical columns.
3. Applies **One-Hot Encoding** (`handle_unknown="ignore"`) to categorical columns.
4. Saves the fitted encoder to `artifacts/encoder/onehot.pkl` (reused by the web app).
5. Creates the target `avg_score` and drops the three individual score columns.
6. Writes the result to `data/processed/processed_data.csv`.

### 3. Model Training — `src/components/model_training.py`
1. Loads the processed data and separates features (`X`) from target (`avg_score`).
2. Trains a **Linear Regression** model.
3. Saves the model to `artifacts/model/model.pkl`.

### 4. Prediction App — `app.py`
1. Loads the saved encoder and model at startup.
2. Receives the five form inputs from the user.
3. Encodes them with the saved encoder, aligns the columns to the model's features, and predicts.
4. Displays the predicted average score.

---

## Setup & Installation

### Prerequisites
- Python 3.10+
- A Kaggle account and API token (only needed for the ingestion step)

### 1. Clone / extract the project
```bash
cd student_performance
```

### 2. Create a virtual environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
pip install scikit-learn joblib
```
> `scikit-learn` and `joblib` are used by the code but are not yet listed in `requirements.txt` — add them to that file so a single install command works.

### 4. Configure Kaggle credentials (for data download)
1. On Kaggle go to **Settings → API → Create New Token** to get `kaggle.json`.
2. Place it where the Kaggle CLI expects it:
   - Windows: `C:\Users\<you>\.kaggle\kaggle.json`
   - macOS / Linux: `~/.kaggle/kaggle.json` (then `chmod 600 ~/.kaggle/kaggle.json`)

> ⚠️ **Never commit `kaggle.json` to GitHub.** Add it to `.gitignore` and rotate the key if it was ever shared.

---

## Running the Project

Run all commands from the **project root** (`student_performance/`).

```bash
# Step 1: Download and extract the dataset
python -m src.pipelines.data_ingestion_pipelines

# Step 2: Preprocess the data and save the encoder
python -m src.pipelines.data_preprocessing_pipeline

# Step 3: Train and save the model
python -m src.pipelines.model_training_pipeline

# Step 4: Launch the web app
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

> The repository already contains the raw data, processed data, encoder and trained model, so you can skip straight to Step 4 to try the app.

---

## Web App Usage

1. Open the app in your browser.
2. Select gender, race/ethnicity, parental education, lunch type and test preparation status.
3. Click the predict button.
4. The predicted **average score** is shown on the page (errors, if any, are displayed too).

---

## Configuration

All paths live in `config/config.yml`:

```yaml
data_ingestion:
  kaggle_dataset: "spscientist/students-performance-in-exams"
  download_dir: "artifacts/download"
  zip_file: "students-performance-in-exams.zip"
  extract_dir: "data/raw"
  dataset_file: "StudentsPerformance.csv"

data_preprocessing:
  extract_data: "data/raw/StudentsPerformance.csv"
  processed_data: "data/processed/processed_data.csv"
  ohencoder_object: "artifacts/encoder/onehot.pkl"

model_training:
  train_data: "data/processed/processed_data.csv"
  model_dir: "artifacts/model"
  model_file: "model.pkl"
```

Change paths here instead of editing the code.

---

## Tech Stack

- **Language:** Python 3.10
- **Data:** pandas
- **ML:** scikit-learn (OneHotEncoder, LinearRegression)
- **Serialization:** joblib / pickle
- **Config:** PyYAML
- **Web:** Flask, HTML, CSS
- **Data source:** Kaggle API

---

## Notes & Possible Improvements

- **Evaluate on held-out data:** `model_training.py` splits the data into train/test and imports `r2_score` / `mean_squared_error`, but currently fits on the full dataset and does not report metrics. Fit on `X_train`, then print R² and RMSE on `X_test`.
- **Try other models:** Random Forest, Gradient Boosting or Ridge/Lasso regression, and compare with cross-validation.
- **Complete `requirements.txt`:** add `scikit-learn` and `joblib` (and pin versions).
- **Update `setup.py`:** the package name is still the placeholder `my_project`.
- **Security:** add `kaggle.json` to `.gitignore`.
- **Add tests and logging** for each pipeline stage.
- **Deployment:** containerise with Docker and deploy to a cloud service.

---

## Author

Shabnam