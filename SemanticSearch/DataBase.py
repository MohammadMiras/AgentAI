import json
from huggingface_hub import InferenceClient
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct
from App import GetSetting

def GenerateCollection(client, collectionName, vectorSize):
    if not client.collection_exists(collectionName):
        client.create_collection(
            collection_name=collectionName,
            vectors_config=VectorParams(
                size=vectorSize,
                distance=Distance.COSINE
            ))

def Save(embeddingVector, payload, entity):
    client_qd = QdrantClient(host = GetSetting("DataBaseServer"), port = GetSetting("DataBasePort"))
    collectionName = GetSetting("DataBaseCollectionName")
    GenerateCollection(client_qd,collectionName,len(embeddingVector))
    point = PointStruct(
        id=entity.id,
        vector=embeddingVector,
        payload=payload
    )
    client_qd.upsert(
        collection_name=collectionName,
        points=[point]
    )

def GetList(vector):
    client_hf = InferenceClient(api_key = GetSetting("ApiAIToken"))
    client_qd = QdrantClient(host = GetSetting("DataBaseServer"), port = GetSetting("DataBasePort"))
    collectionName = GetSetting("DataBaseCollectionName")
    result = client_qd.query_points(
        collection_name=collectionName,
        query=vector,
        limit=1000
    )
    return sorted(result.points, key=lambda p: p.score, reverse=True)

