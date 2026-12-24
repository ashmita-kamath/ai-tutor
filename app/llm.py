"""Two helpers around Ollama: embed() turns text into vectors, chat() asks the LLM."""
import hashlib
import re

import httpx
import numpy as np

from . import config as C


class ModelUnavailable(Exception):
    """Ollama is off, too slow, or a model is missing. main.py turns this into a 503."""


def _post(path, payload, timeout):
    try:
        r = httpx.post(C.OLLAMA_URL + path, json=payload, timeout=timeout)
        r.raise_for_status()
        return r.json()
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            raise ModelUnavailable(f"Model missing. Run: ollama pull {payload['model']}")
        raise ModelUnavailable(f"Ollama returned error {e.response.status_code}.")
    except httpx.TimeoutException:
        raise ModelUnavailable("The model took too long to reply. Please try again.")
    except httpx.HTTPError:
        raise ModelUnavailable("Ollama is not running. Start it with: ollama serve")


def _fake_embed(text):
    v = np.zeros(256, dtype="float32")
    for w in re.findall(r"[a-z]{3,}", text.lower()):
        v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 256] += 1.0
    return v


def embed(texts):
    """Return an (n, d) matrix with every row at length 1, so dot product == cosine similarity."""
    if C.FAKE_MODELS:
        m = np.stack([_fake_embed(t) for t in texts])
    else:
        rows = []
        for i in range(0, len(texts), 16):  # small batches keep memory use low
            data = _post("/api/embed", {"model": C.EMBED_MODEL, "input": texts[i : i + 16]}, 120)
            rows.extend(data["embeddings"])
        m = np.array(rows, dtype="float32")
    n = np.linalg.norm(m, axis=1, keepdims=True)
    n[n == 0] = 1
    return m / n


# nomic-embed-text was trained with these prefixes, so documents and questions must use them.
def embed_docs(texts):
    return embed(["search_document: " + t for t in texts])


def embed_queries(texts):
    return embed(["search_query: " + t for t in texts])


def chat(system, user):
    if C.FAKE_MODELS:
        return "[fake-llm] " + user[-200:]
    data = _post(
        "/api/chat",
        {
            "model": C.CHAT_MODEL,
            "stream": False,
            "options": {"temperature": 0.2, "num_ctx": 4096},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        },
        180,
    )
    return data["message"]["content"].strip()
