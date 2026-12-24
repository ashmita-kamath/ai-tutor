"""Cut clean pages into overlapping chunks that end at sentence boundaries."""
import re

SENTENCE_END = re.compile(r"(?<=[.!?])(?<!Fig\.)\s+(?=[A-Z0-9(])")  # "Fig. 11.7" is not a sentence end
# The title must start with a capital, otherwise the text line "1.5 km?" looks like section 1.5
HEADING = re.compile(r"^\d{1,2}\.\d{1,2}(\.\d{1,2})?\s+[A-Z].{2,80}$|^What you have learnt$", re.M)
MIN_WORDS = 15


def _count(text):
    return len(text.split())


def _join(lines):
    return re.sub(r"(?<=[a-z])- (?=[a-z])", "-", " ".join(lines))  # "well- defined" -> "well-defined"


def _units(text):
    """Yield ("heading", text) or ("para", text). Hard-wrapped lines are joined into paragraphs."""
    para, lines, i = [], text.split("\n"), 0
    while i < len(lines):
        if HEADING.match(lines[i]):
            if para:
                yield "para", _join(para)
                para = []
            title = lines[i]
            # a capital-letters heading can wrap: "11.2.3 SPEED OF SOUND IN DIFFERENT" + "MEDIA"
            if title.isupper() and i + 1 < len(lines) and lines[i + 1].isupper():
                i += 1
                title += " " + lines[i]
            yield "heading", title
        else:
            para.append(lines[i])
        i += 1
    if para:
        yield "para", _join(para)


def _pieces(paragraph, limit):
    """Sentences, with any monster 'sentence' (tables, formulas) split by word count."""
    for sentence in SENTENCE_END.split(paragraph):
        words = sentence.split()
        for i in range(0, len(words), limit):
            yield " ".join(words[i : i + limit])


def chunk_pages(pages, target_words=140, overlap_words=30):
    chunks, section = [], "Introduction"
    buf = []  # list of (sentence, page)
    fresh = 0  # sentences added since the last flush; overlap alone never makes a chunk

    def flush():
        nonlocal buf, fresh
        text = " ".join(s for s, _ in buf)
        if fresh and _count(text) >= MIN_WORDS:
            chunks.append(
                {
                    "id": f"c{len(chunks):03d}",
                    "text": text,
                    "pages": sorted({p for _, p in buf}),
                    "section": section,
                }
            )
        tail, n = [], 0
        for s, p in reversed(buf):
            if n + _count(s) > overlap_words * 1.5:  # one long sentence must not double the chunk
                break
            tail.insert(0, (s, p))
            n += _count(s)
            if n >= overlap_words:
                break
        buf, fresh = tail, 0

    for page in pages:
        for kind, text in _units(page["text"]):
            if kind == "heading":
                flush()
                buf, section = [], text  # never overlap across two topics
                continue
            for piece in _pieces(text, target_words):
                buf.append((piece, page["page"]))
                fresh += 1
                if sum(_count(s) for s, _ in buf) >= target_words:
                    flush()
    flush()
    return chunks
