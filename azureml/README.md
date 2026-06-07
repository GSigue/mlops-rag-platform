# Azure ML — End-to-End Reference Implementation

This `azureml/` subtree is the **proven, end-to-end MLOps pattern** on Azure
Machine Learning: train → track → register → deploy → serve → monitor →
version. Built and run live against an Azure ML workspace.

It uses a small classifier (iris / RandomForest) deliberately — the point is the
*operational pipeline*, not the model. The same path is what the flagship RAG
service plugs into.

## What runs where

| Step | Artifact | Proof |
|------|----------|-------|
| Train | `src/train.py` | tracked job, params + metrics logged |
| Register | model registry | versioned model asset |
| Environment | `env/conda.yaml` | custom env, pinned deps (mlflow 2.16, sklearn 1.5) |
| Deploy | `score/score_v2.py` + managed online endpoint | live scoring URI |
| Serve | endpoint invoke | returns predictions over HTTP |
| Monitor | `monitoring/README.md` | Azure Monitor + App Insights, KQL queries |
| Version | `config/registry.py` + `config/config.yaml` | versioned config asset, model stage tags |

## The environment fix (worth calling out)

The Azure curated `sklearn-1.5` environment shipped a mismatched MLflow that
broke model logging and artifact listing. Fix: a custom environment with pinned
`mlflow==2.16.2` + `scikit-learn==1.5.1`. Serving uses this env, which is why the
endpoint deploys clean even though the notebook's MLflow is still mismatched.

## Cost note

A managed online endpoint runs a dedicated VM billed continuously (no idle
shutdown). Tear down when not demoing:

```python
ml_client.online_endpoints.begin_delete(name="<endpoint>").result()
```

Compute instances should be stopped (not deleted — keeps your notebooks):
Studio → Compute → Stop.

## Next: apply to the flagship RAG service

This pattern is the scaffold. The flagship is the agentic RAG service (see repo
root) wrapped in this same layer — with Langfuse for eval-quality monitoring
alongside Azure Monitor for infra health.
