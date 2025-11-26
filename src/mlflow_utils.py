# src/mlflow_utils.py
"""
Small MLflow helper functions used by the training/eval/promotion scripts.
Relies on MLFLOW_TRACKING_URI env var or pass tracking_uri explicitly.
"""
import os
import mlflow
from mlflow.tracking import MlflowClient

def set_tracking_uri(uri=None):
    if uri:
        mlflow.set_tracking_uri(uri)
    else:
        uri = os.environ.get("MLFLOW_TRACKING_URI")
        if uri:
            mlflow.set_tracking_uri(uri)

def get_client():
    set_tracking_uri()
    return MlflowClient(tracking_uri=os.environ.get("MLFLOW_TRACKING_URI"))

def log_model_pytorch(model, artifact_path="model", registered_model_name=None):
    """
    Logs a PyTorch model object to MLflow and optionally registers it.
    Returns the logged model dict (artifact path) and run id.
    """
    # assumes mlflow.set_tracking_uri already called
    mlflow.pytorch.log_model(model, artifact_path=artifact_path)
    # mlflow.pytorch.log_model writes to runs:/<run_id>/artifact_path
    run_id = mlflow.active_run().info.run_id
    model_uri = f"runs:/{run_id}/{artifact_path}"
    if registered_model_name:
        client = get_client()
        mv = client.create_model_version(registered_model_name, model_uri, run_id)
        return run_id, model_uri, mv.version
    return run_id, model_uri, None

def log_state_dict_as_artifact(state_dict_path, artifact_path="model_state"):
    mlflow.log_artifact(state_dict_path, artifact_path=artifact_path)
    run_id = mlflow.active_run().info.run_id
    artifact_uri = f"runs:/{run_id}/{artifact_path}/{os.path.basename(state_dict_path)}"
    return run_id, artifact_uri

def download_artifact(artifact_uri, dst_path=None):
    """
    Download artifact referenced by artifact_uri (e.g. runs:/... or models:/...)
    Returns local path.
    """
    local = mlflow.artifacts.download_artifacts(artifact_uri=artifact_uri, dst_path=dst_path)
    return local
