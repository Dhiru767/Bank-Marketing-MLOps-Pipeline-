# MLOps Pipeline Setup Notes

This document replaces the original machine-specific setup notes. The original guide contained local absolute paths and literal database/Airflow credentials. Those values should not be reused.

> **Security notice:** Credentials that were committed to a public repository must be considered exposed. Rotate the affected database passwords and Airflow credentials in the environments where they were used. Removing a password from the latest file does not erase it from Git history or make an already exposed credential safe.

## Current reproducibility status

The repository currently contains the pipeline helper scripts and dependency list. The original guide refers to additional files and directories (`dags/bank.py`, `api/app.py`, and `steamlit/main.py`) that were not present in the repository root listing during the documentation review. Confirm these files are committed at the documented paths before following an end-to-end deployment procedure.

Several Python scripts also use database connection settings directly in source code. A complete secure setup requires refactoring those settings to read environment variables before replacing the old credentials with new ones.

## Prerequisites

The original project environment was developed around:

- Ubuntu Linux
- Python 3.11
- Docker
- Apache Airflow 2.9.3
- MySQL/MariaDB and Redis
- MLflow, FastAPI, and Streamlit

The project pins its Python dependencies in [requirements.txt](./requirements.txt). Airflow should be installed using the matching official constraints file to avoid dependency conflicts.

## Recommended local setup

1. Clone the repository and inspect the actual file tree.
2. Install Python 3.11 and Docker.
3. Create and activate a virtual environment.
4. Install the pinned dependencies, following the Apache Airflow constraints for the selected Airflow version.
5. Configure database, Redis, MLflow, and service settings through local environment variables or a secrets manager.
6. Ensure no real credentials, API keys, or private data are committed.
7. Initialize the database and Airflow only after the DAG and all referenced scripts are present.
8. Start the Airflow webserver and scheduler, then trigger the documented DAG.
9. Review task logs and MLflow experiment runs.
10. Start the prediction API and dashboard only after their source files and model artifact are available.

## Environment configuration

Use a local `.env` file or your deployment platform's secret manager for sensitive values. Keep `.env` out of version control.

A future `.env.example` should contain placeholders only, for example:

```dotenv
DB_HOST=localhost
DB_PORT=3306
DB_NAME=bank
DB_USER=replace_me
DB_PASSWORD=replace_me
REDIS_HOST=localhost
REDIS_PORT=6379
MLFLOW_TRACKING_URI=http://localhost:5000
```

These variable names are a recommended configuration contract, not a claim that the current scripts already consume them. Update each database connection in the Python code to read the chosen environment variables before relying on this file.

## Airflow DAG execution

Once the DAG file has been restored to the configured Airflow DAG folder and the dependencies/services are configured:

```bash
airflow dags list
airflow dags trigger bank_ml_full_pipeline_dag
```

The project report documents this task sequence:

```text
activate_env
  -> start_docker
  -> docker_exec
  -> mlflow_task
  -> create_bank_bigtable
  -> ge_validate_bank_data
  -> data_injection
  -> data_preprocessing
  -> model_training
  -> monitor_data_drift_task
  -> monitor_concept_drift_task
```

Use the Airflow Graph and Logs views to inspect each task. Do not assume the DAG can be triggered successfully until the DAG source and all referenced scripts are present and configured.

## Service endpoints described by the project

The project documentation describes these local interfaces:

| Service | Local address |
|---|---|
| Airflow UI | http://localhost:8080 |
| MLflow UI | http://localhost:5000 |
| FastAPI | http://localhost:8000 |
| Streamlit | http://localhost:8501 |

The exact API and dashboard startup commands must be checked against the actual committed source paths.

## Before production or public demonstration

- Rotate any credentials previously committed to the repository.
- Remove hardcoded credentials and absolute paths from all scripts and configuration files.
- Read connection details from environment variables or a secrets manager.
- Use non-default, unique Airflow credentials.
- Restrict database, MLflow, and API network exposure.
- Add authentication to prediction endpoints before exposing them publicly.
- Add a reproducible container configuration and automated tests.
- Store only sanitized screenshots and sample data in the repository.
