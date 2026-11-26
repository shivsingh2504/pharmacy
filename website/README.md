# PharmaFlow dashboard

Static, interactive dashboard for the generated stockout forecasting project. It reads `data/dashboard.json`, which is exported from the current pipeline outputs. The data note remains visible: all daily pharmacy data in this pipeline is synthetic.

## Refresh dashboard data

After regenerating the project outputs, refresh the dashboard bundle from the repository root:

```powershell
py -3.14 website/build_data.py
```

## Run locally

From the project root, start Python's static server:

```powershell
py -3.14 -m http.server 8000 --directory website
```

Then open [http://localhost:8000](http://localhost:8000). `fetch()` needs a local HTTP server; opening `index.html` directly as a `file:` URL does not load the JSON bundle in most browsers.

## Interactions

- Hover an input node, component or ribbon to trace its flow through the pipeline.
- Use the module arrows (or left/right keys) to explore data, features, model, demand forecast and reorder stages.
- Hover a state × medicine circle for its exact counts and click it to inspect pharmacy-level predictions.
- Filter/search the reorder table, change the medicine forecast chart, and open any row for details.
- Projected numbers and evaluation metrics describe the synthetic dataset, not real pharmacies.
