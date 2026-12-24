"""PDF -> clean text, page by page, in the order a person would read it."""
import re

import pymupdf

NOISE = re.compile(r"^(Reprint \d{4}-\d{2}|SCIENCE|SOUND|OUND|C hapter|Q|•)$")
FOOTER_START = 0.9  # bare numbers in the bottom 10% of a page are page numbers


def _clean(text, in_footer=False):
    """Drop noise lines and repeated lines (bold text is printed up to 5 times in this PDF)."""
    out = []
    for ln in (raw.strip() for raw in text.splitlines()):
        ln = re.sub(r"_{3,}", " ", ln)
        ln = re.sub(r"^uestion(s?)$", r"Question\1", ln)  # the big decorative Q is a separate block
        # Only drop bare numbers in the footer: elsewhere "346" is the speed of sound in air (Table 11.1)
        if in_footer and re.match(r"^\d{1,3}$", ln):
            continue
        if not ln or NOISE.match(ln) or (out and ln == out[-1]):
            continue
        out.append(ln)
    return "\n".join(out)


def _is_question_list(text):
    """'1. What is...? 2. How...?' has no answers in it, but would match a student's question best."""
    items = len(re.findall(r"^\d{1,2}\.$", text, re.M))
    return items >= 1 and text.lstrip().startswith("1.") and text.count("?") >= max(1, items / 2)


def extract_pages(pdf_path):
    """Return [{"page": 1, "text": "..."}]. Raises ValueError if the PDF cannot be used."""
    try:
        doc = pymupdf.open(pdf_path)
    except Exception as e:
        raise ValueError(f"Not a valid PDF: {e}")
    with doc:
        if doc.needs_pass:
            raise ValueError("This PDF is password protected.")
        pages, seen, in_exercises = [], set(), False
        for number, page in enumerate(doc, start=1):
            mid, height = page.rect.width / 2, page.rect.height
            blocks = [b for b in page.get_text("blocks") if b[6] == 0]
            # left column top to bottom, then right column top to bottom
            blocks.sort(key=lambda b: (0 if b[0] < mid - 20 else 1, round(b[1]), b[0]))
            parts = []
            for b in blocks:
                text = _clean(b[4], in_footer=b[1] > height * FOOTER_START)
                if text == "What\nyou have\nlearnt":  # decorative heading printed on 3 lines
                    text = "What you have learnt"
                if re.match(r"^Exercises?$", text, re.I):
                    in_exercises = True
                if not text or in_exercises or text in ("Question", "Questions") or _is_question_list(text):
                    continue
                parts.append(text)
            text = "\n".join(parts)
            if text and text not in seen:  # Sound.pdf contains one page twice
                seen.add(text)
                pages.append({"page": number, "text": text})
    if sum(len(p["text"]) for p in pages) < 200:
        raise ValueError("No readable text found. Scanned PDFs are not supported.")
    return pages
