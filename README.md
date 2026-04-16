# Anomaly Detection in Network Traffic

This is the central README for the Network Anomaly Detection project, covering the complete project specification.

## Minimum Viable Product (Phase 1)
- Data ingestion and packet capture simulation (Scapy/dpkt)
- Basic feature extraction (Flow-level stats)
- Initial anomaly detection using Isolation Forest

## Setup
```bash
python -m venv venv
source venv/bin/activate  # Or venv\Scripts\activate on Windows
pip install -r requirements.txt
```

## Structure
- `src/data/`: Data ingestion and preprocessing scripts
- `src/features/`: Feature engineering (tsfresh, statistics)
- `src/models/`: Machine learning models implementations
- `src/utils/`: Configuration and helper functions
