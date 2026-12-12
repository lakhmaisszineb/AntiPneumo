from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
from .routes.prediction import predict_upload, load_model

app = FastAPI(title="AntiPneumo API", version="0.1.0", description="Experimental pneumonia X-ray classification backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1):(184[0-9]{2}|185[0-9]{2}|5173|3000)$",
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)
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
