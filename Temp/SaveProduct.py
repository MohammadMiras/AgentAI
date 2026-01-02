from huggingface_hub import InferenceClient
import requests
from types import SimpleNamespace
import json
from qdrant_client import QdrantClient
from qdrant_client.http.models import VectorParams, Distance, PointStruct
import numpy as np

print("Start Api Vidfactor ... ..")
url = "https://api.vidfactor.com/product/get"
params = {"slug": "ebara-water-pump-cda-200-ml-twin-impl", "domain": "vidfactor.com"}
response = requests.get(url, params=params)
data = json.loads(response.text, object_hook=lambda d: SimpleNamespace(**d))

entityAttributes = data.product.relatedItems.entityAttributes
categories = data.product.relatedItems.categories
entityAttributesString = ", ".join(f"{f.title} = {f.value}" for f in entityAttributes)
categoriesString = ", ".join(f"{c.title}" for c in categories)
print(categoriesString)

embedding_text = (
    f"نام: {data.product.title}, "
    f"برند: {data.product.brandsBrandLocalizedName}, "
    f"دسته‌بندی: {categoriesString}, "
    f"ویژگی‌ها: {entityAttributesString}, "
)

print("End Api Vidfactor ... ..")

print("Start Embedding ... ..")
client_hf = InferenceClient(api_key = "APiToken")

embedding_result = client_hf.feature_extraction(
    embedding_text,
    model="google/embeddinggemma-300m"
)

if isinstance(embedding_result, list) and isinstance(embedding_result[0], list):
    embedding_vector = embedding_result[0]
else:
    embedding_vector = embedding_result


print("Start DB ... ..")

client_qd = QdrantClient(host = GetSetting("DataBaseServer"), port = GetSetting("DataBasePort"))
collectionName = "vidFactor_products"

if not client_qd.collection_exists(collectionName):
    client_qd.create_collection(
        collection_name=collectionName,
        vectors_config=VectorParams(
            size=len(embedding_vector),
            distance=Distance.COSINE
        )
    )
    print("Collection ساخته شد!")



point = PointStruct(
    id=data.product.id,
    vector=embedding_vector,
    payload={
        "name": data.product.title,
        "brand": data.product.brandsBrandLocalizedName,
        "categories": categoriesString,
        "tenant": data.product.tenant,
        "lang": data.product.locale,
        "embeddingText" :embedding_text
    }
    
)

client_qd.upsert(
    collection_name=collectionName,
    points=[point]
)

print(f"Embedding محصول {data.product.title} با موفقیت ذخیره شد!")
