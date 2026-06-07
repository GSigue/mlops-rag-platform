"""Versioned config + model registry helpers (Step 5).

The MLOps signal here: model selection, hyperparameters, and serving config are
not hardcoded or buried in notebooks — they live in a versioned, queryable place.

- config.yaml: the source-of-truth config, version-tagged
- register_config(): pushes config to the workspace as a versioned data asset
- promote_model(): tags a model version as 'production' (a registry alias pattern)
"""
from __future__ import annotations

import argparse

from azure.ai.ml import MLClient
from azure.ai.ml.entities import Data
from azure.ai.ml.constants import AssetTypes
from azure.identity import DefaultAzureCredential


def get_client() -> MLClient:
    return MLClient.from_config(credential=DefaultAzureCredential())


def register_config(ml_client: MLClient, config_path: str, version: str) -> None:
    """Register the config file as a versioned data asset in the workspace."""
    cfg = Data(
        path=config_path,
        type=AssetTypes.URI_FILE,
        name="iris-rf-config",
        version=version,
        description="Versioned training + serving config",
    )
    registered = ml_client.data.create_or_update(cfg)
    print(f"registered config: {registered.name} v{registered.version}")


def promote_model(ml_client: MLClient, model_name: str, version: str,
                  stage: str = "production") -> None:
    """Tag a model version with a lifecycle stage (registry alias pattern)."""
    model = ml_client.models.get(name=model_name, version=version)
    model.tags = {**(model.tags or {}), "stage": stage}
    ml_client.models.create_or_update(model)
    print(f"{model_name} v{version} tagged stage={stage}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="azureml/config/config.yaml")
    p.add_argument("--version", default="1")
    p.add_argument("--model-name", default="iris-rf-classifier")
    p.add_argument("--model-version", default="1")
    args = p.parse_args()

    client = get_client()
    register_config(client, args.config, args.version)
    promote_model(client, args.model_name, args.model_version)
