from qdrant_client import QdrantClient
client = QdrantClient(host = GetSetting("DataBaseServer"), port = GetSetting("DataBasePort"))
collections = client.get_collections().collections
print("Collections :", [c.name for c in collections])

for c in collections:
    print(f"Remove Collection: {c.name}")
    client.delete_collection(c.name)

print("Done")
