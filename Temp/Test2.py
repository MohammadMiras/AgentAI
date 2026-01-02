import requests
from types import SimpleNamespace
import json

url = ""
params = {"slug": "ebara-water-pump-cda-200-ml-twin-impl", "domain": "vidfactor.com"}
response = requests.get(url, params=params)
data = json.loads(response.text, object_hook=lambda d: SimpleNamespace(**d))
entityAttributes = data.product.relatedItems.entityAttributes
categories = data.product.relatedItems.categories
entityAttributesString = ", ".join(f"{f.title} = {f.value}" for f in entityAttributes)
categoriesString = ", ".join(f"{c.title}" for c in categories)
print("Start Ai ...")
prompt = f"""
تو یک متخصص فروشگاه اینترنتی هستی.
یک توضیح کوتاه و فروش‌محور برای محصول زیر بنویس:

نام محصول: {data.product.title}
دسته‌بندی: {categoriesString}
ویژگی‌ها: {entityAttributesString}

قوانین:
- متن فارسی باشد
- حداکثر ۲ پاراگراف
- اغراق نکند
"""

OLLAMA_URL = "http://localhost:11434/api/generate"

result = requests.post(OLLAMA_URL, json={
    "model": "llama3:8b",
    "prompt": prompt,
    "stream": False
}).json()

description = result.get("response", "")
print(description)
