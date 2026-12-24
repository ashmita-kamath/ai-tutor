"""Save and load one topic: data/<topicId>/chunks.json + vectors.npy"""
import hashlib
import json
import os
import shutil
import tempfile

import numpy as np

from . import config as C

_cache = {}


def make_topic_id(pdf_bytes):
    """Same PDF + same settings => same id, so a repeat upload skips the slow embedding step."""
    settings = f"{C.EMBED_MODEL}|{C.CHUNK_WORDS}|{C.OVERLAP_WORDS}|{C.FAKE_MODELS}"
    return hashlib.sha256(pdf_bytes + settings.encode()).hexdigest()[:12]


def topic_dir(topic_id):
    if not (topic_id.isascii() and topic_id.isalnum()):  # blocks ids like ../../etc
        raise ValueError("bad topicId")
    return os.path.join(C.DATA_DIR, topic_id)


def save(topic_id, chunks, vectors, page_count):
    """Write to a temp folder, then rename, so a crash never leaves a half-saved topic."""
    final = topic_dir(topic_id)
    os.makedirs(C.DATA_DIR, exist_ok=True)
    tmp = tempfile.mkdtemp(dir=C.DATA_DIR, prefix="tmp-")
    with open(os.path.join(tmp, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump({"pages": page_count, "chunks": chunks}, f, ensure_ascii=False)
    np.save(os.path.join(tmp, "vectors.npy"), vectors)
    try:
        os.rename(tmp, final)
    except OSError:  # another upload of the same file finished first
        shutil.rmtree(tmp, ignore_errors=True)


def load(topic_id):
    """Return {"pages", "chunks", "vectors"} or None if this topic does not exist."""
    folder = topic_dir(topic_id)
    if topic_id not in _cache:
        path = os.path.join(folder, "chunks.json")
        if not os.path.exists(path):
            return None
        with open(path, encoding="utf-8") as f:
            topic = json.load(f)
        topic["vectors"] = np.load(os.path.join(folder, "vectors.npy"))
        _cache[topic_id] = topic
    return _cache[topic_id]
