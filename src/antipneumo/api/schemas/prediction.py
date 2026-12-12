from pydantic import BaseModel

class PredictionResponse(BaseModel):
    class_name: str
    confidence: float
    probabilities: dict[str, float]

class ModelInfo(BaseModel):
    model_path: str
    image_size: int
    classes: list[str]
    model_loaded: bool
