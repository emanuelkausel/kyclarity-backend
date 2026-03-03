import os
import io
import json
import logging
import asyncio
import secrets
from typing import List, Dict, Any

from fastapi import FastAPI, UploadFile, File, HTTPException, Header, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import pdfplumber
import pytesseract
from pdf2image import convert_from_bytes
from PIL import Image  # benötigt von pdf2image / Pillow

from openai import OpenAI
from fastapi.concurrency import run_in_threadpool

# =============================================================================
# CONFIG
# =============================================================================

PARALLEL_LLM_CALLS = 6          # parallele GPT-Calls
CHUNK_CHAR_LIMIT = 8000         # max. Zeichen pro Chunk
FINAL_MODEL = "gpt-5.2"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("kyclarity")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))


def get_api_key() -> str:
    return os.getenv("KYCLARITY_API_KEY", "").strip()


def is_production_environment() -> bool:
    env = os.getenv("ENV", "").strip().lower()
    render = os.getenv("RENDER", "").strip().lower() == "true"
    return render or env == "production"


def validate_runtime_configuration() -> None:
    api_key = get_api_key()
    if not api_key:
        msg = "Missing required environment variable: KYCLARITY_API_KEY"
        if is_production_environment():
            logger.critical("%s. Refusing to start in production mode.", msg)
            raise RuntimeError(msg)
        logger.warning("%s. Continuing in non-production mode.", msg)
        return

    logger.info("API key auth is active for /extract endpoint.")

# =============================================================================
# FASTAPI APP
# =============================================================================

app = FastAPI(title="KYClarity Ultra-Fast KYC Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event() -> None:
    validate_runtime_configuration()

# =============================================================================
# EXTRACTION — PDF (pdfplumber / OCR)
# =============================================================================


def extract_text_with_pdfplumber(pdf_bytes: bytes) -> List[str]:
    """Seitenweise Text mit pdfplumber extrahieren."""
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        logger.info(
            "pdfplumber: %d Seiten, %d Zeichen",
            len(pages),
            sum(len(p) for p in pages),
        )
        return pages
    except Exception as e:
        logger.error(f"pdfplumber error: {e}")
        return []


def extract_text_with_ocr(pdf_bytes: bytes, lang: str = "deu+eng") -> List[str]:
    """OCR-Fallback mit Tesseract."""
    try:
        images = convert_from_bytes(pdf_bytes)
        texts = [pytesseract.image_to_string(img, lang=lang) for img in images]
        logger.info(
            "OCR: %d Seiten, %d Zeichen",
            len(texts),
            sum(len(t) for t in texts),
        )
        return texts
    except Exception as e:
        logger.error(f"OCR error: {e}")
        return []


def extract_best_text(pdf_bytes: bytes) -> str:
    """Erst pdfplumber, bei zu wenig Text OCR-Fallback."""
    plumber_text = "\n".join(extract_text_with_pdfplumber(pdf_bytes))
    if len(plumber_text.strip()) > 300:
        logger.info(
            "extract_best_text: pdfplumber ausreichend (%d Zeichen)",
            len(plumber_text),
        )
        return plumber_text

    logger.info("extract_best_text: pdfplumber zu wenig, OCR-Fallback")
    ocr_text = "\n".join(extract_text_with_ocr(pdf_bytes))
    return ocr_text


# =============================================================================
# EXTRACTION — GENERIC (TXT, DOCX, PPTX, IMAGES, …)
# =============================================================================


def extract_text_from_generic_bytes(raw: bytes, filename: str, content_type: str) -> str:
    """
    Extrahiert Text aus Nicht-PDF-Dateien (TXT, DOCX, PPTX, Bilder etc.).
    Fällt bei unbekannten Formaten auf UTF-8-Decode zurück.
    """
    filename = (filename or "").lower()
    content_type = (content_type or "").lower()
    ext = os.path.splitext(filename)[1]

    # Klar text-basierte Formate
    if ext in {".txt", ".csv", ".json", ".md"} or content_type.startswith("text/"):
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.decode("utf-8", errors="ignore")

    # Word (DOCX)
    if ext == ".docx" or content_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        try:
            from docx import Document
            doc = Document(io.BytesIO(raw))
            paragraphs = [p.text for p in doc.paragraphs if p.text.strip()]
            return "\n".join(paragraphs)
        except Exception as e:
            logger.error(f"DOCX-Extraktion fehlgeschlagen: {e}")

    # PowerPoint (PPTX)
    if ext == ".pptx" or content_type == "application/vnd.openxmlformats-officedocument.presentationml.presentation":
        try:
            from pptx import Presentation
            prs = Presentation(io.BytesIO(raw))
            texts: List[str] = []
            for slide in prs.slides:
                for shape in slide.shapes:
                    # Viele Shapes (Textboxen, Tabellenzellen etc.) haben ein .text-Attribut
                    if hasattr(shape, "text") and shape.text:
                        texts.append(shape.text)
            return "\n".join(texts)
        except Exception as e:
            logger.error(f"PPTX-Extraktion fehlgeschlagen: {e}")

    # Bilder (JPEG, PNG, etc.) → OCR
    if content_type.startswith("image/") or ext in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}:
        try:
            image = Image.open(io.BytesIO(raw)).convert("RGB")
            text = pytesseract.image_to_string(image, lang="deu+eng")
            return text
        except Exception as e:
            logger.error(f"Bild-OCR fehlgeschlagen: {e}")

    # Fallback: brute-force UTF-8-Decode
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError:
        return raw.decode("utf-8", errors="ignore")


# =============================================================================
# TEXT → CHUNKS
# =============================================================================


def chunk_text(text: str, max_chars: int) -> List[str]:
    """Splittet Text in Chunks mit max_chars Zeichen-Grenze (zeilenweise)."""
    chunks: List[str] = []
    buffer: List[str] = []
    current_len = 0

    for line in text.splitlines():
        line = line.rstrip("\n")
        if not line and not buffer:
            # Leere Zeilen am Anfang ignorieren
            continue

        if current_len + len(line) + 1 > max_chars and buffer:
            chunks.append("\n".join(buffer))
            buffer = []
            current_len = 0

        buffer.append(line)
        current_len += len(line) + 1

    if buffer:
        chunks.append("\n".join(buffer))

    logger.info("Total chunks created: %d", len(chunks))
    return chunks


# =============================================================================
# LLM PROMPTS
# =============================================================================

CHUNK_PROMPT = """
You will receive a chunk of a long corporate/ownership document.
Extract ONLY:

1. entities
2. relationships

Return valid JSON:
{
  "entities": [...],
  "relationships": [...]
}

No explanations. No comments. JSON only.
"""

UBO_PROMPT = """
You will receive two arrays:
1. entities
2. relationships

Your task:
- compute UBOs
- compute ownership/control chains
- detect ambiguities
- produce final KYC graph

Return valid JSON:
{
  "entities": [...],
  "relationships": [...],
  "ubo_analysis": {
    "ubo_list": [...],
    "chains": [...],
    "notes": [...]
  }
}

No explanations. No comments. JSON only.
"""


# =============================================================================
# LLM CALLS
# =============================================================================


async def llm_process_chunk(chunk_text: str) -> Dict[str, Any]:
    """Verarbeitet einen Chunk mit GPT-5.2 und gibt Entities/Relationships zurück."""

    def _call():
        response = client.chat.completions.create(
            model=FINAL_MODEL,
            response_format={"type": "json_object"},
            temperature=0,
            messages=[
                {"role": "system", "content": CHUNK_PROMPT},
                {"role": "user", "content": chunk_text},
            ],
        )
        return response.choices[0].message.content or ""

    raw = await run_in_threadpool(_call)

    try:
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("Chunk result is not a JSON object")
        return data
    except Exception as e:
        logger.error("Failed to parse chunk JSON: %s; raw start: %r", e, raw[:400])
        # Fallback: leere Struktur
        return {"entities": [], "relationships": []}


def _normalize_entity(e: Any) -> Dict[str, Any] | None:
    """
    Stellt sicher, dass wir ein Dict haben.
    - Strings, die JSON enthalten, werden geparst.
    - Alles andere wird verworfen.
    """
    if isinstance(e, dict):
        return e
    if isinstance(e, str):
        # Versuch: vielleicht ist es ein JSON-String
        try:
            parsed = json.loads(e)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            logger.warning("Skipping non-dict entity string: %r", e[:120])
            return None
    logger.warning("Skipping non-dict entity of type %s", type(e))
    return None


def merge_entities(list_of_lists: List[List[Dict]]) -> List[Dict]:
    """Führt Entities aus allen Chunks zusammen (Key: name+type), robust gegen kaputte Einträge."""
    merged: Dict[tuple, Dict] = {}
    skipped = 0

    for block in list_of_lists:
        for raw_e in block:
            e = _normalize_entity(raw_e)
            if e is None:
                skipped += 1
                continue

            name = str(e.get("name", "")).strip().lower()
            etype = str(e.get("type", "")).strip()
            key = (name, etype)

            if key not in merged:
                merged[key] = e

    logger.info("Merged entities: %d (skipped: %d)", len(merged), skipped)
    return list(merged.values())


def _normalize_relationship(r: Any) -> Dict[str, Any] | None:
    """Wie _normalize_entity, nur für Relationships."""
    if isinstance(r, dict):
        return r
    if isinstance(r, str):
        try:
            parsed = json.loads(r)
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            logger.warning("Skipping non-dict relationship string: %r", r[:120])
            return None
    logger.warning("Skipping non-dict relationship of type %s", type(r))
    return None


def merge_relationships(list_of_lists: List[List[Dict]]) -> List[Dict]:
    """Führt Relationships aus allen Chunks zusammen, robust gegen kaputte Einträge."""
    merged: List[Dict] = []
    skipped = 0

    for block in list_of_lists:
        for raw_r in block:
            r = _normalize_relationship(raw_r)
            if r is None:
                skipped += 1
                continue
            merged.append(r)

    logger.info("Merged relationships: %d (skipped: %d)", len(merged), skipped)
    return merged


async def llm_final_ubo(entities: List[Dict], relationships: List[Dict]) -> Dict:
    """Finaler GPT-5.2-Call für UBO-Analyse und Gesamtgraph."""

    payload = {
        "entities": entities,
        "relationships": relationships,
    }

    def _call():
        response = client.chat.completions.create(
            model=FINAL_MODEL,
            response_format={"type": "json_object"},
            temperature=0,
            messages=[
                {"role": "system", "content": UBO_PROMPT},
                {"role": "user", "content": json.dumps(payload)},
            ],
        )
        return response.choices[0].message.content or ""

    txt = await run_in_threadpool(_call)

    try:
        return json.loads(txt)
    except Exception as e:
        logger.error("Failed to parse final UBO JSON: %s; raw start: %r", e, txt[:400])
        raise HTTPException(
            status_code=500,
            detail="Fehler bei der finalen UBO-Auswertung (kein gültiges JSON).",
        )


# =============================================================================
# API ENDPOINTS
# =============================================================================

def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    authorization: str | None = Header(default=None, alias="Authorization"),
) -> None:
    api_key = get_api_key()
    if not api_key:
        raise HTTPException(
            status_code=500,
            detail="Server misconfigured: missing KYCLARITY_API_KEY",
        )
    token = None
    if x_api_key:
        token = x_api_key.strip()
    elif authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(None, 1)[1].strip()
    if not token or not secrets.compare_digest(token, api_key):
        logger.warning("Unauthorized request to /extract (invalid or missing API key)")
        raise HTTPException(status_code=401, detail="Invalid or missing API key")


@app.post("/extract", dependencies=[Depends(require_api_key)])
async def extract(files: List[UploadFile] = File(...)):
    """
    Nimmt ein oder mehrere Dateien entgegen, extrahiert Text (PDF, TXT, DOCX, PPTX, Bilder),
    chunked ihn, ruft GPT-5.2 parallel auf und berechnet danach final die UBO-Struktur.
    Antwortformat ist kompatibel zum Frontend: {"json": "<pretty JSON string>"}.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    # 1) Text extrahieren
    full_text = ""
    for f in files:
        raw = await f.read()
        filename_lower = (f.filename or "").lower()
        content_type = (f.content_type or "").lower()

        if filename_lower.endswith(".pdf") or content_type == "application/pdf":
            text = extract_best_text(raw)
        else:
            text = extract_text_from_generic_bytes(raw, filename_lower, content_type)

        full_text += "\n" + text

    if len(full_text.strip()) < 10:
        raise HTTPException(status_code=400, detail="Kein Text extrahierbar.")

    # 2) Chunking
    chunks = chunk_text(full_text, CHUNK_CHAR_LIMIT)

    # 3) Parallele Chunk-Verarbeitung (Entities + Relationships)
    sem = asyncio.Semaphore(PARALLEL_LLM_CALLS)

    async def guarded_chunk_call(c: str) -> Dict[str, Any]:
        async with sem:
            return await llm_process_chunk(c)

    tasks = [guarded_chunk_call(c) for c in chunks]
    results = await asyncio.gather(*tasks)

    all_entities_lists = [r.get("entities", []) for r in results]
    all_relationship_lists = [r.get("relationships", []) for r in results]

    flat_entities = merge_entities(all_entities_lists)
    flat_relationships = merge_relationships(all_relationship_lists)

    # 4) Finaler UBO-Lauf
    final_output = await llm_final_ubo(flat_entities, flat_relationships)

    # Frontend-kompatibel: JSON als String im Feld "json"
    pretty = json.dumps(final_output, ensure_ascii=False, indent=2)
    return JSONResponse({"json": pretty})


# =============================================================================
# ROOT
# =============================================================================


@app.get("/")
def root():
    return {"status": "ok", "message": "Ultra-Fast KYC Backend running"}
