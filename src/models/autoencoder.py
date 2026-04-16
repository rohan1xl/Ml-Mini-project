import torch
import torch.nn as nn
import pandas as pd
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

class TrafficAutoencoder(nn.Module):
    """
    Tier 2 Deep Learning Architecture:
    Autoencoder for detecting complex anomalies based on reconstruction error.
    """
    def __init__(self, input_dim: int, latent_dim: int = 16):
        super(TrafficAutoencoder, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, latent_dim),
            nn.ReLU()
        )
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
            nn.Sigmoid()  # Assumes features are normalized [0,1]
        )

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

class DeepAnomalyDetector:
    def __init__(self, input_dim: int, threshold_percentile: float = 95.0):
        self.model = TrafficAutoencoder(input_dim)
        self.criterion = nn.MSELoss(reduction='none')
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=1e-3)
        self.threshold = None
        self.threshold_percentile = threshold_percentile
        
    def train(self, df: pd.DataFrame, feature_cols: list, epochs: int = 20):
        """Train the Autoencoder on normal traffic."""
        X = torch.tensor(df[feature_cols].values, dtype=torch.float32)
        
        logger.info("Training Autoencoder...")
        self.model.train()
        for epoch in range(epochs):
            self.optimizer.zero_grad()
            outputs = self.model(X)
            loss = nn.MSELoss()(outputs, X)
            loss.backward()
            self.optimizer.step()
            
        logger.info(f"Training complete. Final Loss: {loss.item():.4f}")
        
        # Compute threshold based on training data reconstruction errors
        self.model.eval()
        with torch.no_grad():
            reconstructed = self.model(X)
            mse_errors = torch.mean(torch.pow(X - reconstructed, 2), dim=1)
            self.threshold = torch.quantile(mse_errors, self.threshold_percentile / 100.0).item()
            logger.info(f"Anomaly threshold set to: {self.threshold:.4f}")

    def predict(self, df: pd.DataFrame, feature_cols: list) -> pd.DataFrame:
        """Score incoming data and flag anomalies."""
        X = torch.tensor(df[feature_cols].values, dtype=torch.float32)
        self.model.eval()
        
        with torch.no_grad():
            reconstructed = self.model(X)
            mse_errors = torch.mean(torch.pow(X - reconstructed, 2), dim=1).numpy()
            
        result_df = df.copy()
        result_df['reconstruction_error'] = mse_errors
        result_df['is_deep_anomaly'] = (mse_errors > self.threshold).astype(int)
        
        return result_df
