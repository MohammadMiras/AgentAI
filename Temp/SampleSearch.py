from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance ,PointStruct

collection_name = "test_vectors"
client = QdrantClient(host = GetSetting("DataBaseServer"), port = GetSetting("DataBasePort"))

search_result = client.query_points(
    collection_name=collection_name,
    query=[0.1, 0.2, 0.29],
    limit=3
)

for result in search_result.points:
    print(result)
