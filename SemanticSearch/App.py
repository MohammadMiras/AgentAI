from dotenv import load_dotenv
import os

def LoadAppSettings():
    load_dotenv()

def GetSetting(key):
    return  os.getenv(key)
