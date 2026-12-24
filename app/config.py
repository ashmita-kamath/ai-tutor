"""All settings in one place. Order of priority: environment variable > tuned.json > default."""
import json
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TUNED_PATH = os.path.join(BASE_DIR, "tuned.json")  # written by scripts/calibrate.py and scripts/eval.py


def _tuned():
    if os.path.exists(TUNED_PATH):
        with open(TUNED_PATH) as f:
            return json.load(f)
    return {}


def _get(name, default):
    return os.getenv(name, _TUNED.get(name, default))


_TUNED = _tuned()

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"  # offline plumbing tests only

CHUNK_WORDS = int(_get("CHUNK_WORDS", 140))
OVERLAP_WORDS = int(_get("OVERLAP_WORDS", 30))
TOP_K = int(_get("TOP_K", 4))
MIN_SIM = float(_get("MIN_SIM", 0.45))  # best chunk below this => refuse
IMG_MIN_SIM = float(_get("IMG_MIN_SIM", 0.50))  # best image below this => no image

MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
DATA_DIR = os.getenv("DATA_DIR", os.path.join(BASE_DIR, "data"))
STATIC_DIR = os.path.join(BASE_DIR, "static")
IMAGE_DIR = os.path.join(STATIC_DIR, "images")
IMAGE_META = os.path.join(BASE_DIR, "data", "images.json")
