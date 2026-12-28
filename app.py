import os
import warnings
from functools import lru_cache

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from PIL import Image

from src.classifier import ROOT, Classifier
from src.requestModel import ChatMessage
from src.services import BENEFITS, answer, details

load_dotenv(ROOT / ".env")
app = FastAPI(title="Fruition")
templates = Jinja2Templates(directory=ROOT / "templates")
app.mount("/static", StaticFiles(directory=ROOT / "static"), name="static")
MAX_BYTES = 4_000_000


@app.middleware("http")
async def limit_request(request: Request, call_next):
    limit = {"/predict": MAX_BYTES + 65536, "/chat": 8192}.get(request.url.path)
    length = request.headers.get("content-length")
    if limit and length and (not length.isdecimal() or len(length) > 10 or int(length) > limit):
        return JSONResponse({"detail": "Request too large."}, status_code=413)
    return await call_next(request)


@lru_cache
def classifier():
    return Classifier(os.getenv("FRUIT_MODEL", "efficient"))


@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(request=request, name="index.html")


@app.get("/health")
def health():
    return {"model": classifier().meta["architecture"], "classes": len(classifier().labels)}


@app.post("/predict")
def predict(file: UploadFile):
    if file.size is not None and file.size > MAX_BYTES:
        raise HTTPException(413, "Choose an image smaller than 4 MB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(file.file, formats=["JPEG", "PNG", "WEBP"]) as image:
                if image.width * image.height > 20_000_000:
                    raise HTTPException(413, "Choose a photo under 20 megapixels.")
                image.load()
                rgb = image.copy()
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise HTTPException(422, "Choose a valid JPEG, PNG or WebP image.")
    model = classifier()
    ranked = model.rank(rgb)
    name, score = ranked[0]
    confidence = round(100 * score, 2)
    result = dict(confidence=confidence, accuracy=confidence,
                  alternatives=[dict(name=n, confidence=round(100*p, 2)) for n, p in ranked])
    if score < model.meta["threshold"]:
        return dict(result, response_code=300, guess=name)
    return dict(result, response_code=200, name=name, full_details=details(name))


@app.post("/chat")
def chat(message: ChatMessage):
    if message.fruit and message.fruit.lower() not in BENEFITS:
        raise HTTPException(422, "Unknown fruit.")
    return {"response": answer(message.fruit, message.message.strip() or "Tell me about this fruit.")}
