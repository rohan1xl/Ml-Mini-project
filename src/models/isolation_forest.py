import pandas as pd
from sklearn.ensemble import IsolationForest
import joblib
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

class AnomalyDetectorMVP:
    """First-tier lightweight anomaly detection using Isolation Forest."""
    
    def __init__(self, **kwargs):
        self.model = IsolationForest(**kwargs)
        self.feature_cols = [
            'flow_duration', 
            'total_packets', 
            'total_bytes', 
            'mean_packet_size', 
            'std_packet_size'
        ]

    def train(self, df: pd.DataFrame) -> None:
        """Trains the Isolation Forest model."""
        if df.empty:
            raise ValueError("Training dataframe is empty")
            
        X = df[self.feature_cols]
        logger.info(f"Training Isolation Forest on {len(X)} flows...")
        self.model.fit(X)
        logger.info("Training complete.")

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Predicts anomalies and assigns anomaly scores."""
        X = df[self.feature_cols]
        # Predict returns 1 for inliers, -1 for outliers
        predictions = self.model.predict(X)
        # Decision function gives anomaly scores (lower means more anomalous)
        scores = self.model.decision_function(X)
        
        result_df = df.copy()
        result_df['is_anomaly'] = (predictions == -1).astype(int)
        result_df['anomaly_score'] = scores
        
        anomalies_found = result_df['is_anomaly'].sum()
        logger.info(f"Anomaly detection complete. Found {anomalies_found} anomalies.")
        return result_df

    def save_model(self, path: str):
        joblib.dump(self.model, path)
        logger.info(f"Model saved to {path}")

    @classmethod
    def load_model(cls, path: str):
        detector = cls()
        detector.model = joblib.load(path)
        return detector
