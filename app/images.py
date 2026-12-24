"""Pick the one diagram that fits the answer, or none."""
import json
import os
import re

import numpy as np

from . import config as C
from . import llm


def load_images():
    with open(C.IMAGE_META, encoding="utf-8") as f:
        items = json.load(f)
    for it in items:
        if not os.path.exists(os.path.join(C.IMAGE_DIR, it["filename"])):
            raise FileNotFoundError(f"images.json lists a missing file: {it['filename']}")
    return items


def with_url(item):
    return {**item, "url": f"/static/images/{item['filename']}"}


def build_image_index(items):
    return llm.embed_docs([f"{i['title']}. {', '.join(i['keywords'])}. {i['description']}" for i in items])


def _keyword_hits(question, keywords):
    """Whole words only, so 'bell' does not match 'belly'."""
    return sum(bool(re.search(rf"\b{re.escape(k)}s?\b", question, re.I)) for k in keywords)


def score_images(question, answer_text, items, img_vecs):
    """0.6 * similarity to the question + 0.4 * similarity to the answer + small keyword bonus."""
    q, a = llm.embed_queries([question, answer_text[:500]])
    scores = 0.6 * (img_vecs @ q) + 0.4 * (img_vecs @ a)
    bonus = [min(0.06, 0.03 * _keyword_hits(question, i["keywords"])) for i in items]
    return scores + np.array(bonus)


def pick_image(question, answer_text, items, img_vecs, grounded=True):
    if not grounded:
        return None  # a refusal must never come with a picture
    scores = score_images(question, answer_text, items, img_vecs)
    best = int(np.argmax(scores))
    if scores[best] < C.IMG_MIN_SIM:
        return None  # a wrong picture is worse than no picture
    return {**with_url(items[best]), "score": round(float(scores[best]), 3)}
