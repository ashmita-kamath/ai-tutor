"""Choose MIN_SIM from real scores. Run: python -m scripts.calibrate samples/Sound.pdf"""
import sys

from app import rag
from scripts.common import build_index, gold, save_tuned, write_readme

chunks, vectors = build_index(sys.argv[1])
inside, outside = [], []
for g in gold():
    if rag.INJECTION.search(g["q"]):
        continue  # stopped by its own gate, so it says nothing about this threshold
    score = rag.retrieve(g["q"], chunks, vectors, k=1)[0][1]
    (outside if g.get("expect_refusal") else inside).append((score, g["q"]))

for name, rows in (("IN the chapter", inside), ("NOT in the chapter", outside)):
    print(f"\n{name}")
    for score, q in sorted(rows):
        print(f"  {score:.3f}  {q}")

low, high = min(inside)[0], max(outside)[0]
threshold = round((low + high) / 2, 3)
print(f"\nlowest inside {low:.3f}, highest outside {high:.3f}, suggested MIN_SIM {threshold}")
if low <= high:
    print("WARNING: the two groups overlap. No single cut-off separates them; look at the questions above.")
save_tuned(MIN_SIM=threshold)
write_readme(
    "calibration",
    f"| | Score |\n|---|---|\n| Lowest question that IS in the chapter | {low:.3f} |\n"
    f"| Highest question that is NOT in the chapter | {high:.3f} |\n| **MIN_SIM chosen (midpoint)** | **{threshold}** |",
)
