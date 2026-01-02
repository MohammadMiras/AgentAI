from huggingface_hub import InferenceClient

def GenerateCode(text):
    client_hf = InferenceClient(api_key = GetSetting("ApiAIToken")) 
    result = client_hf.feature_extraction(
        text,
        model="google/embeddinggemma-300m"
    )
    if isinstance(result, list) and isinstance(result[0], list):
        vector = result[0]
    else:
        vector = result
    return vector
