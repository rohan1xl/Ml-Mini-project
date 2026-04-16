from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import logging
from src.models.isolation_forest import AnomalyDetectorMVP
from src.utils.config import MODELS_DIR

# Setup
app = FastAPI(title="Network Anomaly Detection API", version="1.0.0")
logger = logging.getLogger(__name__)

# Initialize singletons
detector = None

class FlowFeatures(BaseModel):
    flow_duration: float
    total_packets: int
    total_bytes: int
    mean_packet_size: float
    std_packet_size: float

@app.on_event("startup")
async def startup_event():
    global detector
    model_path = MODELS_DIR / "iforest_mvp.joblib"
    try:
        detector = AnomalyDetectorMVP.load_model(model_path)
        logger.info("Model loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load model on startup: {e}")

@app.get("/health")
def health_check():
    return {"status": "healthy"}

@app.post("/predict")
def predict_flow(flow: FlowFeatures):
    if detector is None:
        raise HTTPException(status_code=503, detail="Model not initialized")
        
    # Convert incoming payload to dataframe
    df = pd.DataFrame([flow.model_dump()])
    
    # Predict using MVP model
    result_df = detector.predict(df)
    
    is_anomaly = bool(result_df.iloc[0]['is_anomaly'])
    score = float(result_df.iloc[0]['anomaly_score'])
    
    response = {
        "is_anomaly": is_anomaly,
        "score": score,
        "risk_level": "HIGH" if is_anomaly and score < -0.2 else "LOW",
    }
    return response

# To run: uvicorn src.serving.api:app --reload
