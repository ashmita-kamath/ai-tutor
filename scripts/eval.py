"""Run every golden question through the full system.
python -m scripts.eval samples/Sound.pdf before        measure with the current settings
python -m scripts.eval samples/Sound.pdf before tune   also choose and save IMG_MIN_SIM
python -m scripts.eval samples/Sound.pdf after         measure again after tuning
"""
import sys

import numpy as np

from app import config as C
from app import images, rag
from scripts.common import build_index, gold, save_tuned, write_readme

label = sys.argv[2] if len(sys.argv) > 2 else "after"
tune = "tune" in sys.argv[3:]
items = images.load_images()
img_vecs = images.build_image_index(items)
chunks, vectors = build_index(sys.argv[1])

rows, results = [], []
for g in gold():
    r = rag.answer(g["q"], chunks, vectors)
    best_id, best_score = None, 0.0
    if r["grounded"]:
        scores = images.score_images(g["q"], r["answer"], items, img_vecs)
        best_id, best_score = items[int(np.argmax(scores))]["id"], float(scores.max())
    shown = best_id if best_score >= C.IMG_MIN_SIM else None
    gate_ok = r["grounded"] != bool(g.get("expect_refusal"))
    words_ok = g.get("expect_refusal") or any(w in r["answer"].lower() for w in g["expect_words"])
    img_ok = shown == g["expect_image"]
    results.append((g, best_id, best_score, gate_ok, words_ok, img_ok))
    status = "OK" if gate_ok and words_ok and img_ok else "CHECK"
    print(f"{status:5} top={r['top_score']:.2f} {r['reason']:13} image={shown} ({best_id} {best_score:.2f})  {g['q']}")
    rows.append(
        f"| {g['q']} | {r['top_score']:.2f} | {'answered' if r['grounded'] else 'refused'} | {shown or 'none'} | {status} |"
    )

n = len(results)
totals = [sum(bool(r[k]) for r in results) for k in (3, 4, 5)]
summary = (
    f"MIN_SIM = {C.MIN_SIM}, IMG_MIN_SIM = {C.IMG_MIN_SIM}\n\n"
    f"| Check | Score |\n|---|---|\n| Answered or refused correctly | {totals[0]}/{n} |\n"
    f"| Answer contains an expected key word | {totals[1]}/{n} |\n| Correct image, or correctly none | {totals[2]}/{n} |"
)
print("\n" + summary)
write_readme(
    f"eval-{label}",
    summary + "\n\n<details><summary>All questions</summary>\n\n"
    "| Question | Top score | Result | Image | Status |\n|---|---|---|---|---|\n" + "\n".join(rows) + "\n\n</details>",
)

if tune:
    def correct_at(t):
        return sum((bid if s >= t else None) == g["expect_image"] for g, bid, s, *_ in results)

    grid = [round(float(t), 3) for t in np.arange(0.30, 0.95, 0.005)]
    best = max(correct_at(t) for t in grid)
    good = [t for t in grid if correct_at(t) == best]
    save_tuned(IMG_MIN_SIM=good[len(good) // 2])  # middle of the best range, not its edge
    print(f"best image score {best}/{n} for cut-offs from {good[0]} to {good[-1]}")
