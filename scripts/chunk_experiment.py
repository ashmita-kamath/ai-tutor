"""Which chunk size finds the right text most often? Run: python -m scripts.chunk_experiment samples/Sound.pdf"""
import sys

from app import rag
from scripts.common import build_index, gold, write_readme

questions = [g for g in gold() if g.get("expect_chunk")]
rows = ["| Chunk size (words) | Chunks | Right text ranked 1st | Right text in top 4 |", "|---|---|---|---|"]
for words in (80, 140, 250):
    chunks, vectors = build_index(sys.argv[1], words)
    first = top4 = 0
    for g in questions:
        found = [g["expect_chunk"] in chunks[i]["text"] for i, _ in rag.retrieve(g["q"], chunks, vectors, k=4)]
        first += found[0]
        top4 += any(found)
        if not any(found):
            print(f"  {words} words, missed: {g['q']}")
    rows.append(f"| {words} | {len(chunks)} | {first}/{len(questions)} | {top4}/{len(questions)} |")
print("\n".join(rows))
write_readme("chunks", "\n".join(rows))
