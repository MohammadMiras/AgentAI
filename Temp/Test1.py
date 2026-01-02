
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct

client = QdrantClient(host = GetSetting("DataBaseServer"), port = GetSetting("DataBasePort"))
collectionName = "products25"

points = client.retrieve(
    collection_name=collectionName,
    ids=[1],
)

for p in points:
    print("id:", p.id)
    print("payload:", p.payload)
    # print("vector length:", len(p.vector) if p.vector else None)
