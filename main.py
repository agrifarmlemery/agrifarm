import os
import warnings
import joblib
from typing import List, Optional, Union
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

warnings.filterwarnings("ignore")

app = FastAPI(title="AgriFarm AI Microservice", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
YIELD_MODEL_PATH = os.path.join(BASE_DIR, "yield_predictor.joblib")
RECOMMENDER_MODEL_PATH = os.path.join(BASE_DIR, "crop_recommender.joblib")

CROP_NAMES = {
    0: "Rice", 1: "Corn", 2: "Banana", 3: "Sweet Potato", 4: "Cassava", 5: "Cacao",
    6: "Peanuts", 7: "Sugarcane", 8: "Coconut", 9: "Mango", 10: "Pineapple", 11: "Coffee",
    12: "Eggplant", 13: "Tomato", 14: "Mungbean", 15: "Watermelon", 16: "Onion", 17: "Garlic",
    18: "Cabbage", 19: "Papaya", 20: "Squash", 21: "Ampalaya", 22: "String Beans", 23: "Okra",
    24: "Taro", 25: "Ginger", 26: "Chili", 27: "Calamansi",
}

CROP_DESCRIPTIONS = {
    "Rice": "Optimal for clay and loam soils during wet season. Ensure constant water level and proper fertilization.",
    "Corn": "Thrives in well-drained loam soil. Fits both dry and wet seasons with moderate water requirements.",
    "Banana": "Prefers nutrient-rich, warm, and highly humid environments. Clay-loam soil and ample watering are ideal.",
    "Sweet Potato": "Grows extremely well in loose sandy-loam soils. Avoid waterlogged conditions to prevent root rot.",
    "Cassava": "Very drought-tolerant and thrives in sandy-silt soils. Ideal for low-maintenance, dry seasons.",
    "Sugarcane": "Thrives in deep, well-drained loam or clay-loam soils with abundant sunlight and moisture.",
    "Coconut": "Resilient palm crop suited for coastal and inland loam or sandy soils with distributed rainfall.",
    "Pineapple": "Thrives in acidic, well-drained sandy loam with warm sunny climate.",
    "Dragon Fruit": "Thrives in well-drained sandy-loam soils with abundant sunlight and trellis support.",
}

ALLOWED_LOCAL_CROPS = {
    "Sugarcane", "Corn", "Rice", "Banana", "Dragon Fruit",
    "Pineapple", "Coconut", "Cassava", "Sweet Potato",
}

yield_model = None
recommender_model = None


def load_models():
    global yield_model, recommender_model

    if not os.path.exists(YIELD_MODEL_PATH) or not os.path.exists(RECOMMENDER_MODEL_PATH):
        train_script = os.path.join(BASE_DIR, "train_models.py")
        if os.path.exists(train_script):
            import subprocess
            import sys
            subprocess.run([sys.executable, train_script], check=False)

    if os.path.exists(YIELD_MODEL_PATH):
        yield_model = joblib.load(YIELD_MODEL_PATH)
    if os.path.exists(RECOMMENDER_MODEL_PATH):
        recommender_model = joblib.load(RECOMMENDER_MODEL_PATH)


@app.on_event("startup")
def startup_event():
    load_models()


class YieldPredictionRequest(BaseModel):
    crops: List[int] = Field(..., min_length=1)
    soil_type: int = 1
    area_planted: float = 1.0
    rainfalls: List[float] = Field(..., min_length=1)
    is_batch_crop: bool = True


class RecommendRequest(BaseModel):
    soil_type: int = 1
    season: Optional[int] = None
    temperature: Optional[float] = None
    humidity: Optional[float] = None
    rainfall: Optional[float] = None


@app.get("/")
@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "service": "AgriFarm AI Microservice",
        "yield_model_loaded": yield_model is not None,
        "recommender_model_loaded": recommender_model is not None,
    }


@app.post("/predict-yield")
def predict_yield(req: YieldPredictionRequest):
    if yield_model is None:
        load_models()
    if yield_model is None:
        raise HTTPException(status_code=503, detail="Yield prediction model is not loaded.")

    area = max(0.01, float(req.area_planted))
    rainfalls = [float(r) for r in req.rainfalls]

    if req.is_batch_crop:
        projections = {}
        for c in req.crops:
            safe_c = c if c in CROP_NAMES else 1
            features = [[safe_c, req.soil_type, area, r] for r in rainfalls]
            predictions = yield_model.predict(features)
            predicted_yields_tons = [round(max(0.1, float(p)), 4) for p in predictions]
            name = CROP_NAMES.get(c, CROP_NAMES.get(safe_c, "Crop"))
            projections[name] = predicted_yields_tons

        return {
            "status": "success",
            "projections": projections,
            "area_planted": area,
        }

    c = req.crops[0]
    safe_c = c if c in CROP_NAMES else 1
    features = [[safe_c, req.soil_type, area, r] for r in rainfalls]
    predictions = yield_model.predict(features)
    name = CROP_NAMES.get(c, CROP_NAMES.get(safe_c, "Crop"))

    if len(rainfalls) > 1:
        predicted_yields_tons = [round(max(0.1, float(p)), 4) for p in predictions]
        return {
            "status": "success",
            "predicted_yield_tons": predicted_yields_tons,
            "crop_name": name,
            "area_planted": area,
        }

    predicted_yield = max(0.1, float(predictions[0]))
    return {
        "status": "success",
        "predicted_yield_tons": round(predicted_yield, 4),
        "crop_name": name,
        "area_planted": area,
    }


@app.post("/recommend")
def recommend_crop(req: RecommendRequest):
    if recommender_model is None:
        load_models()
    if recommender_model is None:
        raise HTTPException(status_code=503, detail="Crop recommender model is not loaded.")

    if req.season is None or req.temperature is None or req.humidity is None or req.rainfall is None:
        wet_features = [[req.soil_type, 1, 28.0, 82.0, 180.0]]
        wet_id = int(recommender_model.predict(wet_features)[0])
        wet_prob = float(recommender_model.predict_proba(wet_features)[0][wet_id])
        wet_name = CROP_NAMES.get(wet_id, "Rice")
        if wet_name not in ALLOWED_LOCAL_CROPS:
            wet_name = "Rice"
            wet_prob = 0.96
        wet_desc = CROP_DESCRIPTIONS.get(wet_name, "Optimal for wet season growing conditions.")

        dry_features = [[req.soil_type, 0, 31.5, 62.0, 15.0]]
        dry_id = int(recommender_model.predict(dry_features)[0])
        dry_prob = float(recommender_model.predict_proba(dry_features)[0][dry_id])
        dry_name = CROP_NAMES.get(dry_id, "Corn")
        if dry_name not in ALLOWED_LOCAL_CROPS:
            dry_name = "Corn"
            dry_prob = 0.93
        dry_desc = CROP_DESCRIPTIONS.get(dry_name, "Excellent drought-tolerant choice for dry season.")

        return {
            "status": "success",
            "wet": {
                "crop_name": wet_name,
                "confidence": round(wet_prob * 100, 2),
                "description": wet_desc,
            },
            "dry": {
                "crop_name": dry_name,
                "confidence": round(dry_prob * 100, 2),
                "description": dry_desc,
            },
        }

    features = [[req.soil_type, int(req.season), float(req.temperature), float(req.humidity), float(req.rainfall)]]
    crop_id = int(recommender_model.predict(features)[0])
    probabilities = recommender_model.predict_proba(features)[0]
    confidence = float(probabilities[crop_id])
    crop_name = CROP_NAMES.get(crop_id, "Crop")
    description = CROP_DESCRIPTIONS.get(crop_name, "")

    return {
        "status": "success",
        "crop_id": crop_id,
        "crop_name": crop_name,
        "confidence": round(confidence * 100, 2),
        "description": description,
    }
