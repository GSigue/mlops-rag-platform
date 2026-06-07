# Monitoring (Step 4)

A managed online endpoint auto-emits to **Azure Monitor** + **Application
Insights**. No extra infra to stand up — the signals are there; this doc is how
to see and query them.

## Built-in metrics (Azure Monitor)

Studio → Endpoints → `<endpoint>` → **Monitoring** tab. Out of the box:

- Request latency (P50 / P90 / P99)
- Requests per minute
- Request failures (by HTTP code)
- Deployment CPU / memory / GPU utilization

These are the latency/throughput/error signals from the build plan.

## Custom metrics (App Insights)

`score/score_v2.py` logs a structured JSON line per request. Those land in
Application Insights `traces`. Query them in the App Insights **Logs** blade
(Kusto / KQL):

```kusto
traces
| where message has "prediction"
| extend p = parse_json(tostring(customDimensions))
| project timestamp, latency_ms = todouble(p.latency_ms),
          n_samples = toint(p.n_samples)
| order by timestamp desc
```

Average latency over time:

```kusto
traces
| where message has "prediction"
| extend latency_ms = todouble(parse_json(message).latency_ms)
| summarize avg(latency_ms), percentile(latency_ms, 95) by bin(timestamp, 5m)
```

Error rate:

```kusto
traces
| where message has "prediction_error"
| summarize errors = count() by bin(timestamp, 1h)
```

## RAG-specific monitoring (for the flagship)

When this pattern is applied to the RAG service, the equivalent eval signals
go to **Langfuse** (groundedness, precision, faithfulness, token cost) while
infra signals stay on Azure Monitor. That split — eval quality vs infra health —
is the monitoring story to tell in an interview.
