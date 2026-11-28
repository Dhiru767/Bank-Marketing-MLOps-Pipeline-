# Bank Marketing MLOps Pipeline

An end-to-end machine learning operations project for predicting whether a bank client will subscribe to a term deposit. The project report describes an automated workflow covering data validation, ingestion, preprocessing, model training, experiment tracking, model deployment, and drift monitoring.

> **Repository status:** The current repository root contains the supporting Python scripts and configuration files, but the setup guide also references `dags/bank.py`, `api/app.py`, and `steamlit/main.py`, which were not present in the repository root listing when this README was reviewed. Add or restore those components before expecting the complete Airflow/API/dashboard workflow to run from a fresh clone. The architecture below documents the workflow described in the project report; it is not a claim that every component is currently packaged in this repository.

## Project goals

Bank telemarketing campaigns require staff time, and only a minority of contacted customers subscribe. This project explores a repeatable ML workflow that can prepare campaign data, train a model, track experiments, monitor changes in data, and expose predictions through an application layer.

## Workflow architecture

The project report describes the following Airflow DAG sequence:

```mermaid
flowchart TD
    A[Raw Bank Marketing data] --> B[Create database schema]
    B --> C[Validate data - Great Expectations]
    C --> D[Inject data into MySQL]
    D --> E[Preprocess and engineer features]
    E --> F[Train XGBoost model]
    F --> G[Optuna hyperparameter optimization]
    G --> H[Track runs and model in MLflow]
    H --> I[Data drift monitoring - Evidently]
    I --> J[Concept drift monitoring]
    H --> K[Model serving - FastAPI]
    K --> L[Interactive dashboard - Streamlit]
    O[Apache Airflow orchestration] -. orchestrates .-> B
    O -. orchestrates .-> C
    O -. orchestrates .-> D
    O -. orchestrates .-> E
    O -. orchestrates .-> F
    O -. orchestrates .-> I
    O -. orchestrates .-> J
```

### DAG task order (from the project report)

`activate_env → start_docker → docker_exec → mlflow_task → create_bank_bigtable → ge_validate_bank_data → data_injection → data_preprocessing → model_training → monitor_data_drift_task → monitor_concept_drift_task`

The report describes MLflow as the experiment/model registry, FastAPI as the prediction service, Streamlit as the user interface, and Evidently as the drift-monitoring tool.

## Technology stack

| Area | Technologies |
|---|---|
| Workflow orchestration | Apache Airflow |
| Model | XGBoost, scikit-learn |
| Hyperparameter optimization | Optuna |
| Data validation | Great Expectations |
| Experiment tracking and model registry | MLflow |
| Drift monitoring | Evidently |
| Data processing | Python, pandas, NumPy |
| Database and cache | MySQL/MariaDB, Redis |
| Prediction API | FastAPI, Uvicorn |
| Interactive UI | Streamlit |
| Packaging/runtime | Docker |

## Repository contents

The current root listing includes:

| File | Purpose |
|---|---|
| `conceptdrift.py` | Concept drift monitoring |
| `data_injection.py` | Loads source data into the database |
| `datadrift.py` | Data drift monitoring |
| `ge_validation.py` | Great Expectations validation |
| `model_deploy.py` | MLflow model deployment/alias handling |
| `model_train.py` | XGBoost model training and tuning |
| `preprocessing.py` | Data preprocessing |
| `schema_table.py` | Database schema creation |
| `requirements.txt` | Python dependencies |
| `SETUP.md` | Environment and setup notes |
| `airflow.cfg` | Airflow configuration |

The DAG, API, and Streamlit paths referenced in the original setup notes should be committed to the repository (or the documentation should be updated to their actual locations) before a new contributor follows the full run instructions.

## Setup and execution

Start with [SETUP.md](./SETUP.md). It documents the local environment assumptions and the current reproducibility blockers.

At a high level, a complete run is intended to:

1. Start the database and Redis services.
2. Initialize and start the Airflow webserver and scheduler.
3. Enable and trigger the bank marketing DAG.
4. Monitor task execution and logs in the Airflow UI.
5. Review experiments and model versions in MLflow.
6. Start the prediction API after a model has been registered.
7. Launch the Streamlit interface and send a prediction request.

**Do not copy credentials from old setup notes into a public repository.** Rotate any credentials that have already been committed, move secrets into environment variables or a secret manager, and ensure local `.env` files are ignored by Git.

## Monitoring and reproducibility

The report describes two monitoring stages:

- **Data drift:** checks whether incoming feature distributions have changed relative to the reference data.
- **Concept drift:** checks whether the relationship between features and the target has changed.

MLflow records training experiments and model versions so model runs can be compared and the deployed model can be identified.

## Evidence and screenshots

Selected screenshots below were extracted from the accompanying project report. They document the Airflow workflow, MLflow experiment tracking, FastAPI documentation, and Streamlit prediction interface. The images are report evidence, not a claim that the current repository clone can launch every component without the missing files noted above.\n\n### Airflow DAG execution\n\n![Airflow DAG graph from the project report](docs/images/airflow-dag.webp)\n\n### MLflow experiment tracking\n\n![MLflow experiment tracking panel from the project report](docs/images/mlflow-experiments.webp)\n\n### FastAPI prediction service\n\n![FastAPI interactive documentation from the project report](docs/images/fastapi-docs.webp)\n\n### Streamlit prediction interface\n\n![Streamlit prediction form from the project report](docs/images/streamlit-prediction-form.webp)\n\nDo not upload screenshots containing passwords, API keys, personal data, or private customer information.

## Limitations and next steps

- Restore/commit the Airflow DAG and the API/dashboard source files referenced by the setup guide.
- Replace machine-specific absolute paths with portable configuration.
- Move database credentials and service settings into environment variables; rotate any credentials previously published.
- Add a safe example environment file (placeholders only) and a clear Docker Compose configuration.
- Add automated tests for validation, preprocessing, training, API responses, and monitoring.
- Add sanitized workflow and UI screenshots from the actual running application.
- Add model evaluation metrics from a reproducible run; do not rely on unverified or stale values.

## Academic context

Developed as a Bank Marketing MLOps project for the Data Management and Machine Learning Operations module at Sunway College / Birmingham City University. The accompanying report provides the detailed methodology, implementation evidence, analysis, and future-work discussion.
