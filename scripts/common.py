"""Shared by the measuring scripts."""
import json
import os
import re

from app import chunker, extract, llm
from app import config as C


def gold():
    with open(os.path.join(C.BASE_DIR, "tests", "golden.json"), encoding="utf-8") as f:
        return json.load(f)


def build_index(pdf, words=None, overlap=None):
    pages = extract.extract_pages(pdf)
    chunks = chunker.chunk_pages(pages, words or C.CHUNK_WORDS, C.OVERLAP_WORDS if overlap is None else overlap)
    return chunks, llm.embed_docs([c["text"] for c in chunks])


def save_tuned(**values):
    if C.FAKE_MODELS:
        print("FAKE_MODELS is on, so tuned.json is not saved:", values)
        return
    data = {}
    if os.path.exists(C.TUNED_PATH):
        with open(C.TUNED_PATH) as f:
            data = json.load(f)
    data.update(values)
    with open(C.TUNED_PATH, "w") as f:
        json.dump(data, f, indent=2)
    print("saved to tuned.json:", values)


def write_readme(section, text):
    """Replace the block between <!-- section:start --> and <!-- section:end --> in README.md."""
    if C.FAKE_MODELS:
        print("FAKE_MODELS is on, so README.md is not updated (these numbers mean nothing).")
        return
    path = os.path.join(C.BASE_DIR, "README.md")
    with open(path, encoding="utf-8") as f:
        readme = f.read()
    pattern = rf"(<!-- {section}:start -->\n).*?(<!-- {section}:end -->)"
    readme = re.sub(pattern, lambda m: m[1] + text + "\n" + m[2], readme, flags=re.S)
    with open(path, "w", encoding="utf-8") as f:
        f.write(readme)
    print(f"README.md updated: {section}")
