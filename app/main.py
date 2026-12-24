"""The front desk: checks each request, calls the helpers, returns JSON or a clear error."""
import os
import tempfile

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from . import chunker, extract, images, llm, rag, store
from . import config as C

app = FastAPI(title="AI Tutor")
app.mount("/static", StaticFiles(directory=C.STATIC_DIR), name="static")

IMAGES = images.load_images()
_image_vectors = None


def image_vectors():
    """Built on first use, so the server starts even when Ollama is off."""
    global _image_vectors
    if _image_vectors is None:
        _image_vectors = images.build_image_index(IMAGES)
    return _image_vectors


@app.exception_handler(llm.ModelUnavailable)
def model_unavailable(_, exc):
    return JSONResponse({"detail": str(exc)}, status_code=503)


def get_topic(topic_id):
    try:
        topic = store.load(topic_id)
    except ValueError:
        raise HTTPException(400, "Invalid topicId")
    if topic is None:
        raise HTTPException(404, "Unknown topicId. Upload a PDF first.")
    return topic


@app.get("/")
def home():
    return FileResponse(os.path.join(C.STATIC_DIR, "index.html"))


# Plain "def" (not async) so FastAPI runs these slow calls in worker threads
# and one long upload does not freeze everyone else.
@app.post("/upload")
def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".pdf"):
        raise HTTPException(400, "Only .pdf files are accepted")
    limit = C.MAX_PDF_MB * 1024 * 1024
    data = file.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(413, f"PDF is larger than {C.MAX_PDF_MB} MB")
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "File is not a real PDF")

    topic_id = store.make_topic_id(data)
    topic = store.load(topic_id)
    if topic is None:
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "upload.pdf")
            with open(path, "wb") as f:
                f.write(data)
            try:
                pages = extract.extract_pages(path)
            except ValueError as e:
                raise HTTPException(422, str(e))
        chunks = chunker.chunk_pages(pages, C.CHUNK_WORDS, C.OVERLAP_WORDS)
        if not chunks:
            raise HTTPException(422, "No usable text found")
        store.save(topic_id, chunks, llm.embed_docs([c["text"] for c in chunks]), len(pages))
        topic = store.load(topic_id)
    return {"topicId": topic_id, "pages": topic["pages"], "chunks": len(topic["chunks"])}


class ChatIn(BaseModel):
    topicId: str
    question: str = Field(max_length=500)

    @field_validator("question")
    @classmethod
    def not_blank(cls, v):
        v = v.strip()
        if len(v) < 2:
            raise ValueError("Please type a question")
        return v


@app.post("/chat")
def chat(body: ChatIn):
    topic = get_topic(body.topicId)
    res = rag.answer(body.question, topic["chunks"], topic["vectors"])
    image = None
    if res["grounded"]:
        image = images.pick_image(body.question, res["answer"], IMAGES, image_vectors())
    return {
        "answer": res["answer"],
        "image": image,
        "sources": res["sources"],
        "debug": {"top_score": round(res["top_score"], 3), "reason": res["reason"]},
    }


@app.get("/images/{topic_id}")
def list_images(topic_id: str):
    get_topic(topic_id)
    return [images.with_url(i) for i in IMAGES]
