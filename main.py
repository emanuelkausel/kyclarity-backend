import os
import io
import json
import logging
import asyncio
from typing import List, Dict, Any
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

import pdfplumber
import pytesseract
from pdf2image import convert_from_bytes
from PIL import Image

from openai import OpenAI
from fastapi.concurrency import run_in_threadpool

# =============================================================================
# CONFIG
# =============================================================================

PARALLEL_LLM_CALLS = 6            # <—— deine Wahl
CHUNK_CHAR_LIMIT = 8000           # viel kleiner = viel schneller
FINAL_MODEL = "gpt-5.2"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("kyclarity")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# =============================================================================
# FASTAPI
# =============================================================================

app = FastAPI(title="KYClarity Ultra-Fast Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =============================================================================
# EXTRACTION — pdfplumber / OCR
# =============================================================================

def extract_text_with_pdfplumber(pdf_bytes: bytes) -> List[str]:
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            pages = [page.extract_text() or "" for page in pdf.pages]
        return pages
    except Exception as e:
        logger.error(f"pdfplumber error: {e}")
        return []


def extract_text_with_ocr(pdf_bytes: bytes, lang="deu+eng") -> List[str]:
    try:
        images = convert_from_bytes(pdf_bytes)
        texts = [pytesseract.image_to_string(img, lang=lang) for img in images]
        return texts
    except Exception as e:
        logger.error(f"OCR error: {e}")
        return []


def extract_best_text(pdf_bytes: bytes) -> str:
    text = "\n".join(extract_text_with_pdfplumber(pdf_bytes))
    if len(text.strip()) > 300:
        return text
    ocr = "\n".join(extract_text_with_ocr(pdf_bytes))
    return ocr


def extract_text_from_generic_bytes(raw: bytes) -> str:
    try:
        return raw.decode("utf-8")
    except:
        return raw.decode("utf-8", errors="ignore")

# =============================================================================
# TEXT → CHUNKS
# =============================================================================

def chunk_text(text: str, max_chars: int) -> List[str]:
    chunks = []
    buffer = []

    current_len = 0
    for line in text.split("\n"):
        if current_len + len(line) > max_chars:
            chunks.append("\n".join(buffer))
            buffer = []
            current_len = 0
        buffer.append(line)
        current_len += len(line)

    if buffer:
        chunks.append("\n".join(buffer))

    logger.info(f"Total chunks created: {len(chunks)}")
    return chunks

# =============================================================================
# PARALLEL GPT CALL (ENTITIES + RELATIONSHIPS)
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

async def llm_process_chunk(chunk_text: str) -> Dict[str, Any]:
    def _call():
        response = client.chat.completions.create(
            model=FINAL_MODEL,
            messages=[
                {"role": "system", "content": CHUNK_PROMPT},
                {"role": "user", "content": chunk_text},
            ],
        )
        return response.choices[0].message.content

    raw = await run_in_threadpool(_call)
    try:
        return json.loads(raw)
    except:
        return {"entities": [], "relationships": []}

# =============================================================================
# ENTITY & RELATIONSHIP MERGING
# =============================================================================

def merge_entities(list_of_lists: List[List[Dict]]) -> List[Dict]:
    merged = {}
    for block in list_of_lists:
        for e in block:
            key = (e.get("name", "").lower(), e.get("type", ""))
            if key not in merged:
                merged[key] = e
    return list(merged.values())


def merge_relationships(list_of_lists: List[List[Dict]]) -> List[Dict]:
    rels = []
    seen = set()

    for block in list_of_lists:
        for r in block:
            key = (
                r.get("from", ""),
                r.get("to", ""),
                r.get("type", ""),
                str(r.get("share_or_vote_percentage")),
            )
            if key not in seen:
                seen.add(key)
                rels.append(r)

    return rels

# =============================================================================
# FINAL UBO RUN
# =============================================================================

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
  "ubo_analysis": {...},
  "ambiguities": [...]
}
"""

async def llm_final_ubo(entities: List[Dict], relationships: List[Dict]) -> Dict:
    payload = {
        "entities": entities,
        "relationships": relationships,
    }

    def _call():
        response = client.chat.completions.create(
            model=FINAL_MODEL,
            messages=[
                {"role": "system", "content": UBO_PROMPT},
                {"role": "user", "content": json.dumps(payload)},
            ],
        )
        return response.choices[0].message.content

    txt = await run_in_threadpool(_call)
    return json.loads(txt)

# =============================================================================
# MAIN ENDPOINT
# =============================================================================

@app.post("/extract")
async def extract(files: List[UploadFile] = File(...)):

    # 1. RAW TEXT EXTRACTION
    full_text = ""

    for f in files:
        raw = await f.read()
        if f.filename.lower().endswith(".pdf"):
            text = extract_best_text(raw)
        else:
            text = extract_text_from_generic_bytes(raw)

        full_text += "\n" + text

    if len(full_text.strip()) < 10:
        raise HTTPException(400, "Kein Text extrahierbar.")

    # 2. CHUNKING
    chunks = chunk_text(full_text, CHUNK_CHAR_LIMIT)

    # 3. PARALLEL GPT CALLS (ENTITIES + RELATIONSHIPS)
    tasks = [llm_process_chunk(c) for c in chunks]
    results = await asyncio.gather(*tasks)

    all_entities = [r.get("entities", []) for r in results]
    all_relationships = [r.get("relationships", []) for r in results]

    flat_entities = merge_entities(all_entities)
    flat_relationships = merge_relationships(all_relationships)

    # 4. FINAL UBO RUN
    final_output = await llm_final_ubo(flat_entities, flat_relationships)

    return JSONResponse(final_output)

# =============================================================================
# ROOT
# =============================================================================

@app.get("/")
def root():
    return {"status": "ok", "message": "Ultra-Fast KYC Backend running"}
