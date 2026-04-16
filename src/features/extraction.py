import pandas as pd
import numpy as np

def group_into_flows(packet_df: pd.DataFrame, flow_timeout: float = 60.0) -> pd.DataFrame:
    """
    Groups individual packet items into aggregated 5-tuple flows.
    For MVP, simply aggregates by src_ip, dst_ip, src_port, dst_port, protocol.
    """
    if packet_df.empty:
        return pd.DataFrame()
        
    packet_df['flow_id'] = packet_df.apply(
        lambda x: f"{x['src_ip']}-{x['dst_ip']}-{x['src_port']}-{x['dst_port']}-{x['protocol']}", 
        axis=1
    )
    
    # Feature extraction per flow
    flows = packet_df.groupby('flow_id').agg(
        flow_duration=('timestamp', lambda x: x.max() - x.min()),
        total_packets=('timestamp', 'count'),
        total_bytes=('length', 'sum'),
        mean_packet_size=('length', 'mean'),
        std_packet_size=('length', 'std')
    ).reset_index()
    
    # Fill NaN for std deviation if single packet
    flows['std_packet_size'] = flows['std_packet_size'].fillna(0)
    
    return flows

def anonymize_ips(df: pd.DataFrame, columns=['src_ip', 'dst_ip']) -> pd.DataFrame:
    """Simple functional mock for IP consistent hashing"""
    # In a real scenario, use consistent hashing like SHA256 + salt
    # Keeping raw for the MVP mock unless specified
    return df
