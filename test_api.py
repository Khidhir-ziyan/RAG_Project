"""Test apakah Mistral API Key valid."""
import os
from dotenv import load_dotenv

load_dotenv(override=True)

api_key = os.getenv("MISTRAL_API_KEY")
if not api_key:
    print("❌ MISTRAL_API_KEY tidak ditemukan di .env!")
    exit(1)

print(f"API Key: {api_key[:10]}...{api_key[-5:]}")
print(f"Length: {len(api_key)} karakter")

# Test dengan Mistral AI
try:
    from langchain_mistralai import ChatMistralAI
    llm = ChatMistralAI(model="mistral-small-latest", temperature=0)
    response = llm.invoke("Halo, balas dengan satu kata: OK")
    print(f"✅ API Key VALID! Response: {response.content}")
except Exception as e:
    error_msg = str(e)
    if "invalid" in error_msg.lower() or "401" in error_msg:
        print("❌ API Key TIDAK VALID!")
        print("Buat baru di: https://console.mistral.ai/api-keys/")
    elif "429" in error_msg:
        print("⚠️ Rate limit. Tunggu beberapa menit.")
    else:
        print(f"⚠️ Error: {error_msg[:300]}")
