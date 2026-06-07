"""Scoring script with custom monitoring (Step 4).

Adds to the basic init/run:
- structured logging of every request (latency, input size, prediction)
- these logs flow to Application Insights automatically on a managed endpoint
- a /custom metric pattern you can chart in Azure Monitor
"""
import json
import logging
import os
import pickle
import time

import numpy as np

logger = logging.getLogger("iris-scoring")
logger.setLevel(logging.INFO)

model = None


def init():
    global model
    model_dir = os.getenv("AZUREML_MODEL_DIR")
    model_path = None
    for root, _, files in os.walk(model_dir):
        for fn in files:
            if fn.endswith(".pkl"):
                model_path = os.path.join(root, fn)
    if model_path is None:
        raise FileNotFoundError(f"no .pkl under {model_dir}")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    logger.info(json.dumps({"event": "model_loaded", "path": model_path}))


def run(raw_data):
    start = time.time()
    try:
        data = json.loads(raw_data)["data"]
        arr = np.array(data)
        preds = model.predict(arr).tolist()
        latency_ms = round((time.time() - start) * 1000, 2)

        # structured log -> App Insights -> chartable in Azure Monitor
        logger.info(json.dumps({
            "event": "prediction",
            "n_samples": int(arr.shape[0]),
            "n_features": int(arr.shape[1]) if arr.ndim > 1 else 1,
            "latency_ms": latency_ms,
            "predictions": preds,
        }))
        return {"predictions": preds, "latency_ms": latency_ms}
    except Exception as e:
        logger.error(json.dumps({"event": "prediction_error", "error": str(e)}))
        raise
