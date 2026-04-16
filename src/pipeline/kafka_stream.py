import json
import time
import logging
from kafka import KafkaProducer, KafkaConsumer
from src.features.extraction import group_into_flows
from src.serving.api import FlowFeatures
import pandas as pd
import requests

logger = logging.getLogger(__name__)

KAFKA_BROKER = 'localhost:9092'
RAW_TOPIC = 'raw_network_traffic'
ANOMALY_TOPIC = 'detected_anomalies'
API_URL = 'http://localhost:8000/predict'

def start_producer(df_packets: pd.DataFrame):
    """Simulates real-time network traffic arriving at Kafka"""
    producer = KafkaProducer(
        bootstrap_servers=KAFKA_BROKER,
        value_serializer=lambda v: json.dumps(v).encode('utf-8')
    )
    
    logger.info("Starting Kafka Producer...")
    for index, row in df_packets.iterrows():
        producer.send(RAW_TOPIC, row.to_dict())
        time.sleep(0.01) # Simulate real-time continuous flow

def start_consumer_pipeline():
    """Consumes raw traffic, groups it natively, and queries the serving API"""
    consumer = KafkaConsumer(
        RAW_TOPIC,
        bootstrap_servers=KAFKA_BROKER,
        value_deserializer=lambda x: json.loads(x.decode('utf-8')),
        auto_offset_reset='earliest',
        enable_auto_commit=True
    )
    
    packet_buffer = []
    logger.info("Starting Kafka Consumer processing pipeline...")
    
    for message in consumer:
        packet_buffer.append(message.value)
        
        # Micro-batching for flow aggregation (e.g., every 100 packets)
        if len(packet_buffer) >= 100:
            df = pd.DataFrame(packet_buffer)
            flows = group_into_flows(df)
            
            # Send to API for real-time scoring
            for _, flow in flows.iterrows():
                payload = {
                    "flow_duration": flow['flow_duration'],
                    "total_packets": flow['total_packets'],
                    "total_bytes": flow['total_bytes'],
                    "mean_packet_size": flow['mean_packet_size'],
                    "std_packet_size": flow['std_packet_size']
                }
                
                try:
                    response = requests.post(API_URL, json=payload)
                    result = response.json()
                    if result.get("is_anomaly"):
                        logger.warning(f"🚨 ANOMALY DETECTED: {flow['flow_id']} | Risk: {result['risk_level']} (Score: {result['score']:.3f})")
                except Exception as e:
                    logger.error(f"API Error: {e}")
                    
            packet_buffer = [] # Reset buffer

if __name__ == "__main__":
    print("Run `start_producer` and `start_consumer_pipeline` in separate processes/threads.")
