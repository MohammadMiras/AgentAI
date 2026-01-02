from huggingface_hub import InferenceClient
import requests
from types import SimpleNamespace
import json
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct
import numpy as np

client_hf = InferenceClient(api_key= "")
client_qd = QdrantClient(host = GetSetting("DataBaseServer"), port = GetSetting("DataBasePort"))

collectionName = "vidFactor_products"

query_text = "پمپ آب ابارا برای مصارف صنعتی"

embedding_result = client_hf.feature_extraction(
    query_text,
    model="google/embeddinggemma-300m"
)

if isinstance(embedding_result, list) and isinstance(embedding_result[0], list):
    query_vector = embedding_result[0]
else:
    query_vector = embedding_result

query_vector = [float(x) for x in query_vector]


search_result = client_qd.query_points(
    collection_name=collectionName,
    query=query_vector,
    limit=5 
)

for p in search_result.points:
    print("ID:", p.id)
    print("Payload:", p.payload)
    print("Score:", p.score)  # نزدیکی semantic
    print("----")
