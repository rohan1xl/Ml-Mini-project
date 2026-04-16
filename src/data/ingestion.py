import os
import glob
import logging
import pandas as pd
import kagglehub

logger = logging.getLogger(__name__)

class KaggleIngestor:
    """Ingests the CICIDS2017 dataset via Kagglehub."""
    
    def __init__(self, dataset_handle: str = "ericanacletoribeiro/cicids2017-cleaned-and-preprocessed"):
        self.dataset_handle = dataset_handle
        self.path = None

    def download_dataset(self) -> str:
        logger.info(f"Downloading dataset {self.dataset_handle} from Kaggle (this may take a few minutes)...")
        self.path = kagglehub.dataset_download(self.dataset_handle)
        logger.info(f"Dataset downloaded/found at: {self.path}")
        return self.path

    def load_data(self, sample_size: int = 50000) -> pd.DataFrame:
        if not self.path:
            self.download_dataset()
            
        csv_files = glob.glob(os.path.join(self.path, "**/*.csv"), recursive=True)
        if not csv_files:
            raise FileNotFoundError("No CSV files found in the dataset.")
            
        logger.info(f"Loading data from {os.path.basename(csv_files[0])}...")
        
        # Read a chunk for quick execution
        df = pd.read_csv(csv_files[0], nrows=sample_size)
        
        # Clean column names (strip whitespace)
        df.columns = df.columns.str.strip()
        
        # Map CICIDS2017 flow properties to our MVP expected features
        rename_map = {
            'Flow Duration': 'flow_duration',
            'Total Fwd Packets': 'total_packets_fwd',
            'Total Backward Packets': 'total_packets_bwd',
            'Total Length of Fwd Packets': 'total_bytes_fwd',
            'Total Length of Bwd Packets': 'total_bytes_bwd',
            'Packet Length Mean': 'mean_packet_size',
            'Packet Length Std': 'std_packet_size',
            'Label': 'Label'
        }
        
        df = df.rename(columns=rename_map)
        
        # Calculate derived summary columns used by IsolationForest
        if 'total_packets_fwd' in df.columns:
            df['total_packets'] = df.get('total_packets_fwd', 0) + df.get('total_packets_bwd', 0)
            df['total_bytes'] = df.get('total_bytes_fwd', 0) + df.get('total_bytes_bwd', 0)
            
            # If missing exact packet math, infer it
            if 'mean_packet_size' not in df.columns:
                df['mean_packet_size'] = df['total_bytes'] / df['total_packets'].replace(0, 1)
            if 'std_packet_size' not in df.columns:
                df['std_packet_size'] = 0.0
                
        # Drop rows with NaN or infinite values (common in CICIDS2017)
        import numpy as np
        df.replace([np.inf, -np.inf], np.nan, inplace=True)
        df = df.dropna()
        
        # Re-attach fake flow_id if missing, just for display logs later
        if 'flow_id' not in df.columns:
            df['flow_id'] = [f"FLOW-{i}" for i in range(len(df))]
        
        logger.info(f"Successfully cleaned and loaded {len(df)} flow records.")
        return df
