from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct

client = QdrantClient(host = GetSetting("DataBaseServer"), port = GetSetting("DataBasePort"))
collection_name = "test_vectors"

if client.collection_exists(collection_name):
    client.delete_collection(collection_name)

client.create_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(size=5, distance=Distance.COSINE)
)
vector = [0.1, 0.2, 0.3, 0.4, 0.5]

point = PointStruct(
    id=1,
    vector=vector,
    payload={"name": "test"}
)
client.upsert(collection_name=collection_name, points=[point])

points, _ = client.scroll(collection_name=collection_name, limit=10)
for p in points:
    print("id:", p.id)
    print("payload:", p.payload)
    print("vector:", p.vector)  # در نسخه جدید vector به صورت خودکار موجود است
