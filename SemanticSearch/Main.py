from ProductsHelper import GetProductFromApi ,GetFeaturedProducts ,GenerateEmbeddingTest,GetAllProductFromApi
from EmbeddingHelper import GenerateCode
from DataBase import Save

products = GetAllProductFromApi()

for product in products:
    embeddingText = GenerateEmbeddingTest(product)
    vector = GenerateCode(embeddingText)
    entityAttributes = product.relatedItems.entityAttributes
    categories = product.relatedItems.categories
    entityAttributesString = ", ".join(f"{f.title} = {f.value}" for f in entityAttributes)
    categoriesString = ", ".join(f"{c.title}" for c in categories)
    payload = {
        "id": product.id,
        "name": product.title,
        "brand": product.brandsBrandLocalizedName,
        "categories": categoriesString,
        "tenant": product.tenant,
        "lang": product.locale,
        "embeddingText" :embeddingText
    }    
    Save(vector,payload, product )
    print(f"Done :{product.id}")


