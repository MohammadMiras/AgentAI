from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance ,PointStruct

collection_name = "test_vectors"
client = QdrantClient(host = GetSetting("DataBaseServer"), port = GetSetting("DataBasePort"))

client.recreate_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(
        size=3,
        distance=Distance.COSINE
    )
)

print("Collection created")

points = [
    PointStruct(
        id=1,
        vector=[0.1, 0.2, 0.3],
        payload={
            "text": "این یک تست ساده است",
            "type": "demo"
        }
    )
]

client.upsert(
    collection_name=collection_name,
    points=points
)

print("Vector inserted")

