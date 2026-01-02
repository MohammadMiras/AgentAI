from EmbeddingHelper import GenerateCode
from DataBase import GetList
from LLmServices import LLmServices

userContent="""
     سلام من نیاز به یک هواکش سانتریفیوژه لابرگ نیازدارم که
     C درجه حفاظت 
     و برق مصرفی  تکفاز 220 وات
"""
data = LLmServices(userContent)
text = data["CanonicalText"]
vector = GenerateCode(text)
products = GetList(vector)

for product in products:
    print("id:", product.id)
    print("score:", product.score)
    print("payload:", product.payload)
    print("=================")
