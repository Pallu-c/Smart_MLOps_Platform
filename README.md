# Smart MLOps Platform with IoT Integration

A real-data dashboard for dataset profiling, model training, model comparison, monitoring, drift detection, alerts, lifecycle history and IoT telemetry. Existing Dataset ML and IoT ML workflows remain separate.

## Supported upload formats

CSV, TSV, TXT, XLSX, XLS, XLSM, XLSB, ODS, JSON, JSONL/NDJSON, Parquet, Feather, HTML tables, XML records, PDF tables and DOCX tables. Documents must contain extractable structured tables to be used for supervised ML; scanned PDFs/images and free-form prose are not automatically converted into training data.

## Large files and practical limits

The Flask app defaults to a 300 MiB upload limit, configurable with `MAX_UPLOAD_MB`, and streams uploaded file bytes to disk. This allows a 253 MB file under the default limit. There is no meaningful promise of literally unlimited files: parsing/training still depends on available disk space, RAM, CPU, and the data format. CSV/Excel and most parsers currently load the parsed table into memory for profiling and model training, so a 253 MB workbook can require substantially more than 253 MB of RAM. The fast Rust-backed `python-calamine` parser is required for XLSX/XLSM files of 100 MiB or more; install all dependencies from `backend/requirements.txt`. If the machine runs out of RAM, use a smaller CSV extract or run on a machine with more memory. Check `GET /api/health` for free upload-storage space and the supported extensions. A reverse proxy or hosting provider may impose its own limit.

## Setup (Windows PowerShell)

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python app.py
```

Open `http://127.0.0.1:5000`.

If PowerShell blocks activation, run this in the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

## IoT

POST real JSON telemetry to `/api/iot/ingest`, for example:

```json
{
  "device_id": "ESP32-01",
  "timestamp": "2026-09-01T18:30:00+05:30",
  "temperature": 29.4,
  "humidity": 67.2,
  "pressure": 1008.4
}
```

Optional MQTT forwarding is in `backend/iot/mqtt_worker.py`. The platform does not generate fake sensor readings. Accuracy-based retraining requires real labelled telemetry containing the deployed model's target field.

## Database and storage

SQLite is stored at `backend/data/neoml.db`; uploaded files are stored at `backend/data/uploads/`; trained model artifacts are stored at `backend/data/models/`. Keep these directories backed up if you need to retain project history and trained models. Do not delete the database while the app is running.

## Notes

- Model training requires a suitable target column and enough labelled examples. Files can still be profiled when training is not possible; the dashboard explains why.
- Final Accuracy/F1/R² metrics are computed on a final untouched test split, not fabricated. Candidate selection uses a separate validation split.
- PDF/DOCX parsing is best-effort and only reliable structured tables are used for training.

## Market-basket / transaction datasets

Headerless CSV transaction lists with different numbers of comma-separated items per row, plus common fixed-width padded basket files such as `Market_Basket_Optimisation.csv`, are detected as market-basket data. The pipeline preserves every transaction (including the first row), profiles the file, and computes frequent items and pairwise association metrics (support, confidence, lift). This mode does not require a target column and does not pretend to train a supervised model. It uses observed records only. The association-rule implementation is a lightweight pairwise method, not a full arbitrary-size Apriori implementation.

## Verification notes for the improved build

- Python compile check passed for the backend modules.
- JavaScript syntax check passed for the dashboard script.
- The uploaded `Market_Basket_Optimisation.csv` was parsed as 7,501 transactions and 119 distinct items; the pipeline returned association insights without requiring a target column.
- A small synthetic classification and regression smoke test completed successfully in the development environment. These are software smoke tests, not claims about real-world predictive quality.
- The full HTTP app was not integration-tested in the build environment because Flask and python-calamine were not installed there; install `backend/requirements.txt` and run the app locally to verify your machine-specific environment.


Models tab display fix (Oct 2026): for market-basket datasets, the Models panel now displays the association analysis and its metrics instead of only the supervised-training-not-applicable notice. These are association-rule results, not a supervised prediction model.


## Robustness update (Oct 2026)

- When a suitable supervised target is not detected, the pipeline no longer silently assumes the last column is the target. It returns an explicit target-free analysis with category frequencies and strongest numeric correlations.
- Excel workbooks are scanned for the first non-empty readable worksheet instead of assuming the first worksheet contains data. The selected sheet and available sheet names are attached as DataFrame metadata.
- Model fitting is capped at a deterministic 5,000-row sample for larger tables to avoid excessive model-training time; profiling still uses the loaded table. This is a practical safeguard, not support for literally unlimited file sizes.
- Upload HTTP errors are shown in the dashboard with clearer fallback messages, and detailed client errors are logged to the browser console. Parser failures should return an explanatory API error instead of silently producing no result.
- A successful Python/JavaScript syntax check was run for this package. Flask was not installed in the build environment, so the complete HTTP app could not be end-to-end tested here.


## Dataset workflow selection (updated)

- Rectangular tables are profiled first. Association rules run **only** when the CSV parser identifies a variable-width transaction/basket file; they are not used as a generic fallback.
- Supervised model comparison starts only when a known target-like column is detected or a target is explicitly supplied to the API. The system does not silently treat an arbitrary last column as a target.
- Target-free tabular data receives category summaries, bounded numeric correlations, and (when there are enough usable numeric columns and rows) K-Means clustering plus Isolation Forest anomaly detection.
- Large supervised tables are sampled deterministically to at most 5,000 rows for model fitting. SVM is only included on smaller training sets to avoid unbounded runtime; permutation importance uses a bounded holdout sample. Large XLSX files use the Rust-backed Calamine parser when installed (included in requirements), with a read-only OpenPyXL fallback. Dataset profile counts are still computed from the loaded dataset. This is a runtime safeguard, not a claim that every possible file format or schema is suitable for every ML method.
- Supported file extensions are listed by `/api/health`. Files that cannot be reliably converted into a table should return an explicit error instead of fabricated ML results.


## Added project-suitable safeguards

- **Data Contract Guard:** read-only checks flag duplicate/blank column names, all-missing columns, constant columns, and high missingness. These are warnings, not silent data edits.
- **Dataset fingerprint:** the upload response includes a SHA-256 fingerprint of the original file bytes to help trace which file produced a run.
- **Safer target inference:** generic columns named `sales` or `revenue` are not automatically assumed to be prediction targets; use an explicit target in the API for those datasets.
- **Metric display:** classification metrics are displayed as percentages; regression errors and R² are displayed as numeric values rather than being mislabeled as percentages.

## Verification performed for this package revision

- Backend Python modules passed `compileall`.
- Frontend `app.js` passed `node --check`.
- Direct pipeline smoke tests passed for a labeled classification CSV, an unlabeled numeric/categorical CSV (unsupervised profile with clustering/anomaly detection), and a variable-width market-basket CSV.
- Flask is not installed in the build environment, so a full HTTP/browser integration test was not performed here. Large real-world workbooks and every supported format have not all been tested; actual runtime remains dependent on available memory, CPU, optional format dependencies, and dataset suitability.


## Performance graphs (added)

The dashboard now includes separate graph areas for the uploaded file dataset and the IoT telemetry stream.

- **Uploaded dataset:** overall data-quality indicators, per-column missing-value counts, histograms for numeric columns, frequency bars for categorical columns, market-basket item frequencies where applicable, and measured model evaluation metrics when a model is trained. Histogram counts and summary values are calculated from the full uploaded dataset; the interface limits the number of displayed feature charts to keep the page responsive.
- **IoT telemetry:** line charts for numeric sensor fields over time, with observed minimum, maximum, average, and latest value; plus basic stored-reading/device counts. These charts use real stored telemetry only. They remain empty until real readings are ingested.
- **Separate views:** dataset-upload graphs are shown in Data Intelligence; sensor graphs are shown in IoT Gateway. They are not combined into one data series.
- **Task-aware metrics:** model graphs use metrics returned by the relevant evaluation workflow. Target-free, clustering, and association-rule datasets do not receive a fabricated classification-accuracy score.

The IoT graphs display the latest 200 stored readings returned by the status endpoint, while dataset histograms/counts are computed from all loaded rows. Very wide files display charts for a bounded set of eligible columns to keep rendering manageable.


## Feature guide (also available in the dashboard)

Open **Feature Guide** in the left navigation for an explanation of each module. Summary:

1. **Overview and lifecycle:** run-level row/column counts, quality summary, problem type, candidate model and stage status.
2. **Dataset upload:** accepts supported tabular and structured-table files, parses the content, computes a SHA-256 file fingerprint and starts profiling.
3. **Data quality and preparation:** reports missingness, duplicate rows, data types and quality warnings; modeling paths apply suitable preprocessing. The original uploaded file is not silently overwritten.
4. **Dataset performance graphs:** quality indicators, missing values by column, numeric histograms, category frequencies, basket item frequencies, and task-specific model metrics when available. The number of displayed feature graphs is limited to keep the page responsive; profile statistics are computed over the loaded table.
5. **Feature analysis:** category summaries, numeric correlations and model feature-importance results where supported. These are associations, not proof of causation.
6. **Model Center:** supervised classification/regression when a suitable target exists; target-free clustering/anomaly analysis when applicable; association metrics only for transaction/basket data.
7. **Evaluation:** classification, regression, clustering and basket tasks use different metrics. A metric is omitted when it is not meaningful or not available.
8. **IoT Gateway:** receives real JSON readings through `/api/iot/ingest`; optional MQTT integration is in `backend/iot/mqtt_worker.py`. Sensor records remain separate from manual dataset uploads.
9. **Monitoring and drift:** inspects available reference/current observations. Drift flags are investigation signals; labeled outcomes are needed for meaningful live model-accuracy monitoring.
10. **Alerts and retraining:** depend on implemented checks, thresholds and available labels/data; they do not imply that an unconfigured production model has been deployed.
11. **History and persistence:** SQLite database at `backend/data/neoml.db`, uploads at `backend/data/uploads/`, model artifacts at `backend/data/models/`. Back up these folders.
12. **Performance safeguards:** files are streamed to disk, but parsing and profiling can require RAM. Large-data model fitting is bounded/sampled; unsupported or unparseable files should return an error rather than invented results.

### Technology stack in plain language

- **Python:** core language for data processing and ML.
- **Flask:** serves the API and dashboard.
- **Pandas / NumPy:** tabular data manipulation and numerical calculations.
- **Scikit-learn:** preprocessing, model training/evaluation, clustering and anomaly detection.
- **SQLite:** local application record storage.
- **Joblib:** saving/loading trained model artifacts.
- **Paho-MQTT:** optional message-broker integration for IoT.
- **HTML, CSS, JavaScript:** web interface and visualizations.
- **Format parsers listed in `requirements.txt`:** read Excel, JSON, Parquet, PDF/DOCX tables and other supported inputs.

### How to read the graphs

- **Completeness:** percentage of non-missing cells.
- **No duplicate rows:** percentage of rows not counted as duplicates by the profile.
- **Missing values by column:** number of missing cells in each displayed column.
- **Numeric distribution:** binned counts from observed numeric values.
- **Category frequency:** counts of common observed values.
- **Model metrics:** computed evaluation results for the selected task; classification percentage metrics and regression error values use different scales.
- **IoT line charts:** the latest stored real sensor readings returned by the status endpoint, not simulated data. They remain empty until actual telemetry is ingested.

**Verification caveat:** a feature being present in the UI or documentation does not prove every environment-specific path is production-ready. Verify full HTTP/browser operation, your actual file formats, MQTT credentials/hardware, and model deployment/retraining behavior in the target environment.


## All-model performance graph update

The Model Center compares classification candidates using validation macro-F1, with validation accuracy, macro precision/recall and F1 in the comparison table. The selected model is refit on train+validation data and final metrics are measured on a separate untouched test split. Failed candidates are not assigned scores. For regression datasets, the interface correctly shows R², MAE and RMSE instead of claiming that regression has classification accuracy. Existing dataset and IoT graphs, lifecycle, monitoring, drift, alerts, history, data-quality checks, target-free clustering/anomaly analysis, and transaction-only market-basket analysis remain in the uploaded base package. The interface theme is set to Warm Ivory, Terracotta, Olive Green and Sand Beige.


## Dashboard chart update (Oct 2026)

- The model comparison panel retains a horizontal bar chart for classification-model accuracy comparison only. Non-comparison summaries (dataset quality, missing values, distributions, feature importance and drift) are displayed as value tables rather than bar charts.
- The Overview now includes an SVG line chart across all nine lifecycle stages: Data, Preparation, EDA, Features, Training, Evaluation, Deployment, Monitoring and Retraining. Its y-axis is a **status-derived workflow-progress indicator**, not model accuracy: complete/not-required/not-applicable = 100, ready = 85, pending = 45, waiting/blocked = 0. The lifecycle status cards remain available beside it.
- Smoke tests run during this update: Python compilation; JavaScript syntax; supervised classification with automatic `target` detection and model comparison; target-free numeric/categorical analysis with clustering/anomaly detection; and supervised training with missing feature values (median/mode imputation in the model pipeline).
- Environment limitation: Flask is not installed in the build environment, so the HTTP server and browser-to-backend flow could not be fully end-to-end tested here. Install dependencies from `backend/requirements.txt` and run `python app.py` to verify locally. Hardware/MQTT sensor delivery requires the user's actual device/broker and was not hardware-tested.


## Correctness and safety fixes in the current build

The latest build changes below supersede any older historical notes above that describe a different model-selection or monitoring behavior.

- **Leakage guard:** obvious target-proxy columns in the IBM-style HR dataset (including `CF_attrition label` and `CF_current Employee` for an `Attrition` target), identifiers, and constant/empty columns are excluded from training and listed in the model response.
- **Defensible model selection:** data is split into train, validation and untouched test sets. Candidates are selected using validation macro-F1 for classification or validation R² for regression. The champion is refit on train+validation; final metrics are reported on the untouched test split. Classification metrics include macro precision/recall/F1 and a confusion matrix. Imbalanced-class performance should be inspected rather than relying on accuracy alone.
- **Drift scope:** IoT telemetry is only compared with reference statistics for numeric features actually used by the active model. Unrelated sensor fields are stored but do not create false model predictions or drift alerts. Current drift detection is a mean-shift screen, not a complete statistical drift test.
- **Production health:** offline test metrics are not mislabeled as live production health. Production health remains `WAITING` until compatible telemetry arrives; true live predictive performance requires labelled outcomes.
- **Safe retraining:** candidate retraining requires compatible labelled records and compares champion/candidate on the same held-out telemetry rows. Candidates are rejected if feature/class schema differs or if they do not improve by the configured minimum margin. Retraining is not triggered by unlabelled sensor data.
- **Inference API:** `POST /api/predict` accepts a JSON object containing the exact active model feature names. It returns a prediction and, where supported, class probabilities.
- **Rollback:** `POST /api/models/rollback` reactivates the most recent archived model with an existing artifact. `POST /api/models/<id>/activate` activates a specific retained model version.
- **Upload protection:** upload size defaults to 50 MB (`MAX_UPLOAD_MB` can be set deliberately); the backend binds to `127.0.0.1` by default. Configure `HOST` and `CORS_ORIGINS` deliberately for remote deployment.
- **Versioning:** each successful model training run receives an incrementing version label.

### Prediction API example

```json
{
  "features": {
    "Age": 35,
    "Business Travel": "Travel_Rarely",
    "Department": "Research & Development",
    "Over Time": "Yes"
  }
}
```

This is only an example fragment. The request must contain **every feature listed by the active model**; use the `required_features` list returned when a request is incomplete. The HR dataset's exact categories and features should be taken from the trained model response.

### Current verification status

- Python modules compile successfully.
- Frontend JavaScript passes `node --check`.
- Direct pipeline smoke test passed against the uploaded 1,470-row HR dataset, including exclusion of known attrition proxies and final test metrics.
- A full Flask HTTP/browser integration test and actual MQTT hardware test still require installing the listed dependencies and running the app in the target environment. Do not describe those paths as verified until that test has been run.


### Run the included ML contract tests

From the `backend` directory, after installing `requirements.txt`:

```powershell
python -m unittest discover -s tests -v
```

The tests check that obvious target proxies and identifiers are excluded, validation and test evaluation remain separate, and regression tasks receive regression metrics.


## Classification and missing-value decisions

- Target detection suggests a target only when name-based evidence is unambiguous; it never blindly selects the last column. If multiple target-like columns exist, the system skips supervised training and lists candidates so the user can choose a target in the dashboard. If no candidate is recognized, the user can select a column manually.
- Task type defaults to classification for text/categorical targets and numeric binary targets; numeric targets with more than two distinct values default to regression. Numeric targets with 3–20 distinct values trigger a dashboard warning to confirm the task. The dashboard's Task type selector lets the user explicitly choose Classification or Regression, which is important for numeric category codes such as ratings 1–5. The automatic choice is a heuristic, not semantic understanding.
- The dashboard uses a terracotta-and-olive palette with a cream background and high-contrast navigation.
- Missing target labels are removed from the supervised training sample. Numeric features use median imputation and categorical features use most-frequent imputation, fit on training data only. Features with at least 90% missing values are excluded from supervised model features and listed in the report; lower-missingness features are imputed. The source upload is not rewritten.
- Classification and regression smoke tests, target inference checks, missing-feature tests, and fixed-width market-basket parser tests are included under `backend/tests`.


## Product-review and free-text datasets (Oct 2026)

- Review/comment/description columns are detected conservatively and vectorized with TF-IDF (unigrams and bigrams) instead of one-hot encoding every unique review as a separate category. This supports common labelled product-review datasets when a target such as `rating`, `sentiment`, or another label is selected.
- Numeric rating targets (for example, 1–5 stars) should use **Classification** when the goal is to predict star categories; Auto-detect may interpret a multi-valued numeric target as regression. Select the target column and task type in the dashboard before rerunning the pipeline.
- Text vectorization is fitted inside each training/validation pipeline, keeping learned vocabulary out of the held-out test set. Performance still depends on label quality, dataset size, class balance, and how representative the test split is.
