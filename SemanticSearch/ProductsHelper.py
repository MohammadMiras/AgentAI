from qdrant_client.http.models import VectorParams, Distance, PointStruct
from huggingface_hub import InferenceClient
from qdrant_client import QdrantClient
from types import SimpleNamespace
import numpy as np
import json
import requests

def GenerateEmbeddingTest(product):
    entityAttributes = product.relatedItems.entityAttributes
    categories = product.relatedItems.categories
    entityAttributesString = ", ".join(f"{f.title} = {f.value}" for f in entityAttributes)
    categoriesString = ", ".join(f"{c.title}" for c in categories)

    embeddingText = (
        f"نام: {product.title}, "
        f"برند: {product.brandsBrandLocalizedName}, "
        f"دسته‌بندی: {categoriesString}, "
        f"ویژگی‌ها: {entityAttributesString}, "
    )
    return embeddingText

def GetProductFromApi():
    
    print("Start Api Vidfactor ... ..")
    url = f"{GetSetting("ApiAIToken")}/product/get"
    params = {"slug": "ebara-water-pump-cda-200-ml-twin-impl", "domain": GetSetting("Domain")}
    response = requests.get(url, params=params)
    data = json.loads(response.text, object_hook=lambda d: SimpleNamespace(**d))
    return data.product

def GetFeaturedProducts():    
    url = f"{GetSetting("ApiAIToken")}/VidfactorProducts/FeaturedProductsCategorized"
    params = {"domain": GetSetting("Domain")}
    response = requests.get(url, params=params)
    data = json.loads(response.text, object_hook=lambda d: SimpleNamespace(**d))
    return data.allProducts.data

def GetAllProductFromApi():
    url = f"{GetSetting("ApiAIToken")}/VidfactorProducts/GetAllProduct"
    params = {"domain": GetSetting("Domain")}
    response = requests.get(url, params=params)
    data = json.loads(response.text, object_hook=lambda d: SimpleNamespace(**d))
    return data.products
