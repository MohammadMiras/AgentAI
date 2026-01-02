import os
import json
import requests
from types import SimpleNamespace
from dotenv import load_dotenv

load_dotenv()

url = os.getenv("APiUrl")
params = {"domain":  os.getenv("Domain") }
response = requests.get(url, params=params)
data = json.loads(response.text, object_hook=lambda d: SimpleNamespace(**d))
allProducts = data.allProducts.data
products = []
for product in allProducts:
    productObj = SimpleNamespace()
    productObj.name = product.title
    productObj.attributes = ", ".join(f"{f.title} = {f.value}" for f in product.relatedItems.entityAttributes)
    productObj.categories = ", ".join(f"{f.title}" for f in product.relatedItems.categories)
    products.append(productObj)

products_text = "\n".join(
    f"نام محصول: {p.name}\nدسته‌بندی: {p.categories}\nویژگی‌ها: {p.attributes}"
    for p in products
)

print(products_text)

print("Start Ai ...")
prompt = f"""
تو یک مشاور فروشگاه اینترنتی هستی.
یک کاربر این محصول را مشاهده کرده: پمپ آب ابارا CDA 2.00 ML
ویژگی‌ها: توان مصرفی = 2 اسب_1.5kw, ارتفاع مکش = 60.5 متر

لطفاً از بین محصولات  محصول مرتبط یا مکمل از بین محصولات زیر پیشنهاد بده:
{products_text}

قوانین:
- پیشنهادها به فارسی باشند
- دلیل مرتبط بودن هر محصول را کوتاه توضیح بده
"""
OLLAMA_URL = "http://localhost:11434/api/generate"

result = requests.post(OLLAMA_URL, json={
    "model": "llama3:8b",
    "prompt": prompt,
    "stream": False
}).json()

# پاسخ مدل
description = result.get("response", "")
print(description)
