# AntiPneumo Frontend

React + TypeScript + Vite interface for the experimental AntiPneumo backend.

## Development

```bash
cd /home/zineb/Documents/AntiPneumo
./run.sh
```

Or start the frontend independently:

```bash
cd frontend
VITE_API_BASE_URL=http://127.0.0.1:8001 npm run dev -- --host 127.0.0.1 --port 5173
```

## Tests

```bash
npm test
npm run build
```

`./run.sh` selects two available ports in `18473–18573` and passes the selected Backend URL to Vite through `VITE_API_BASE_URL`. For a standalone Vite session, configure `VITE_API_BASE_URL` with the URL of the running FastAPI server.

The frontend reads live health, model, and prediction data from FastAPI. Experiment comparisons and the checked-in federated validation history come from the project reports in `public/data`. The reports distinguish held-out test metrics from validation metrics. Kafka and Spark show “Not verified” because the Backend exposes no health endpoints for them.

Local browser inference is unavailable: the current PyTorch `.pth` model requires a Python/PyTorch runtime, and no browser-compatible ONNX or WebNN artifact is available.
