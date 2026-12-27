import json
import os
from dotenv import load_dotenv
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

from pathlib import Path

# ==========================================
# 1️⃣ Setup
# ==========================================
load_dotenv()

# Load provider and configuration
config_path = Path(__file__).resolve().parents[3] / "config.json"
with open(config_path, "r") as f:
    config = json.load(f)

def load_llm():
    print("\n [load_llm()] started")
    try:
        print(f"\n [load_llm()] config: {config}")

        provider = config["provider"]  # Extracts 'ollama'
        print(f"\n [load_llm()] provider: {provider}")

        # Grab the specific provider's block (e.g., config['ollama'])
        cfg = config[provider]

        # Initialize LLM
        if provider == "openai":
            return ChatOpenAI(
                    model=cfg.get("model"),
                    temperature=cfg.get("temperature", 0.6),
                    max_tokens=cfg.get("max_tokens", 250),
                    api_key=os.getenv("OPENAI_API_KEY"),
                )
        elif provider == "gemini":
            return ChatGoogleGenerativeAI(
                model=cfg.get("model"),
                temperature=cfg.get("temperature", 0.6),
                max_output_tokens=cfg.get("max_output_tokens", 250),
                google_api_key=os.getenv("GOOGLE_API_KEY"),
            )
        elif provider == "ollama":
            return ChatOllama(
                model=cfg.get("model"),
                temperature=cfg.get("temperature", 0.6)
            )
        else:
            raise ValueError(f"Unsupported provider: {provider}")
    except Exception as error:
        print(f"\n [load_llm()] error: {error!r}")
        raise