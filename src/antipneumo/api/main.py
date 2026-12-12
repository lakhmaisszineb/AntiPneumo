from fastapi import FastAPI, UploadFile, File
from pathlib import Path
from .routes.prediction import predict_upload, load_model

app = FastAPI(title="AntiPneumo API", version="0.1.0", description="Experimental pneumonia X-ray classification backend")
status = {"state": "ready", "current_round": 0, "metrics": []}

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": load_model() is not None}

@app.get("/api/model/info")
def model_info():
    path = "models/global_model/final_global_model.pth"
    return {"model_path": path, "image_size": 128, "classes": ["NORMAL", "PNEUMONIA"], "model_loaded": load_model(path) is not None}

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    return await predict_upload(file)

@app.get("/api/training/status")
def training_status():
    return status

@app.get("/api/training/metrics")
def training_metrics():
    path = Path("models/global_model/training_history.json")
    if path.exists():
        import json
        return json.loads(path.read_text())
    return status["metrics"]
