import io
import os
import logging
from typing import List, Dict, Any

import pdfplumber
import pytesseract
from pdf2image import convert_from_bytes
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI

import asyncio
from fastapi.concurrency import run_in_threadpool

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("kyclarity")

# -----------------------------------------------------------------------------
# FastAPI App und OpenAI-Client
# -----------------------------------------------------------------------------
app = FastAPI(title="KYClarity Backend", version="1.0")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------------------
# Extraktionsfunktionen
# -----------------------------------------------------------------------------
def extract_text_with_pdfplumber(pdf_bytes: bytes) -> List[str]:
    """
    Extrahiert Text aus einem PDF mithilfe von pdfplumber.
    Gibt eine Liste der Seitentexte zurück.
    """
    texts: List[str] = []
    try:
        with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
            for i, page in enumerate(pdf.pages):
                page_text = page.extract_text() or ""
                texts.append(page_text)
        logger.info(
            "pdfplumber hat %d Seiten mit insgesamt %d Zeichen extrahiert.",
            len(texts),
            sum(len(t) for t in texts),
        )
    except Exception as e:
        logger.exception("Fehler bei pdfplumber: %s", e)
    return texts


def extract_text_with_ocr(pdf_bytes: bytes, lang: str = "deu+eng") -> List[str]:
    """
    OCR-Fallback mit Tesseract, wenn das PDF im Wesentlichen
    nur gescannte Bilder enthält.
    """
    texts: List[str] = []
    try:
        images = convert_from_bytes(pdf_bytes)
        for idx, img in enumerate(images):
            txt = pytesseract.image_to_string(img, lang=lang)
            texts.append(txt)
        logger.info(
            "OCR hat %d Seiten mit insgesamt %d Zeichen extrahiert.",
            len(texts),
            sum(len(t) for t in texts),
        )
    except Exception as e:
        logger.exception("Fehler bei der OCR-Extraktion: %s", e)
    return texts


def detect_if_text_too_sparse(texts: List[str], min_total_chars: int = 200) -> bool:
    """
    Entscheidet heuristisch, ob der von pdfplumber extrahierte Text
    zu spärlich ist und deshalb OCR als Fallback genutzt werden sollte.
    """
    total_chars = sum(len(t or "") for t in texts)
    logger.info("pdfplumber hat insgesamt %d Zeichen geliefert.", total_chars)
    return total_chars < min_total_chars


def extract_best_text(pdf_bytes: bytes) -> Dict[str, Any]:
    """
    Versucht zuerst pdfplumber. Wenn zu wenig Text extrahiert wird,
    wird auf OCR zurückgefallen. Es wird zusätzlich ein Info-Feld
    mitgegeben, welche Methode verwendet wurde und welche Warnungen es gibt.
    """
    warnings: List[str] = []

    plumber_texts = extract_text_with_pdfplumber(pdf_bytes)
    if not plumber_texts:
        warnings.append("pdfplumber konnte keinen Text extrahieren; OCR wird erzwungen.")
        ocr_texts = extract_text_with_ocr(pdf_bytes)
        method = "ocr"
        texts = ocr_texts
    else:
        if detect_if_text_too_sparse(plumber_texts):
            warnings.append(
                "pdfplumber hat sehr wenig Text extrahiert; OCR wird ergänzend genutzt."
            )
            ocr_texts = extract_text_with_ocr(pdf_bytes)
            combined = []
            max_len = max(len(plumber_texts), len(ocr_texts))
            for i in range(max_len):
                text_p = plumber_texts[i] if i < len(plumber_texts) else ""
                text_o = ocr_texts[i] if i < len(ocr_texts) else ""
                combined.append(text_p + "\n\n[OCR-Fallback]\n\n" + text_o)
            method = "pdfplumber+ocr"
            texts = combined
        else:
            method = "pdfplumber"
            texts = plumber_texts

    total_chars = sum(len(t) for t in texts)
    logger.info(
        "extract_best_text verwendet Methode '%s' mit %d Zeichen Gesamttext.",
        method,
        total_chars,
    )

    return {
        "texts": texts,
        "method": method,
        "warnings": warnings,
    }


def extract_text_from_generic_bytes(raw_data: bytes) -> str:
    """
    Fallback für Nicht-PDF-Dateien (z. B. TXT, einfache DOCX-Payloads etc.).
    Versucht UTF-8 zu dekodieren, ignoriert notfalls fehlerhafte Bytes.
    """
    try:
        return raw_data.decode("utf-8")
    except UnicodeDecodeError:
        # Notfalls problematische Bytes ignorieren
        return raw_data.decode("utf-8", errors="ignore")


# -----------------------------------------------------------------------------
# LLM-Systemprompt (aus neuem main.py, erweitert)
# -----------------------------------------------------------------------------
FINAL_PROMPT = """
You will receive one or multiple uploaded documents in arbitrary formats
(PDF, Word, PowerPoint, images/scans, diagrams). The documents are related
to KYC, corporate structures, M&A or similar legal/financial contexts.

They may be in any major Western language (e.g. English, German, French,
Spanish, Italian, Portuguese, Dutch). Your task is to automatically
detect the language, understand the content, and extract all relevant
corporate-structure information across ALL documents.

Extract the following elements comprehensively and consistently:

1. Entities
   - Legal entities (companies, partnerships, foundations, SPVs, trusts, funds)
   - Natural persons
   - Trusts and contractual structures
   - For each entity, include at least:
     - id: a stable technical id (string, unique within this JSON)
     - name
     - type (e.g. "company", "person", "foundation", "trust", "fund", "other")
     - jurisdiction (if identifiable)
     - roles (e.g. "shareholder", "director", "beneficial owner", "trustee", ...)
     - identifiers (e.g. company register number, date of birth)
     - additional_attributes for all other relevant details

2. Relationships
   - Shareholding and control relationships (including percentages of shares/votes)
   - Appointment relationships (e.g. directors, managing directors, proxies, trustees)
   - Contractual relationships (e.g. trust deeds, shareholder agreements)
   - For each relationship:
     - from (entity/person id)
     - to (entity/person id)
     - type (e.g. "owns", "controls", "directs", "trustee_of")
     - share_or_vote_percentage if applicable
     - description (human-readable summary in the original language of the document)

3. UBO analysis
   - Determine all ultimate beneficial owners (natural persons).
   - For each UBO:
     - person_id
     - ultimate_ownerships: list of objects containing:
       - entity_id
       - effective_ownership_percentage
       - reasoning (short textual explanation how this percentage was derived)
   - Also include:
     - candidates: persons that might be UBOs but where the evidence is unclear
     - notes: general remarks about the UBO situation

4. Ambiguities and missing information
   - List any unclear or missing details relevant for KYC and UBO analysis
     (e.g. unreadable parts, references to external documents, unclear control structures).
   - For each ambiguity:
     - description
     - affected_entities_or_relationships: list of ids or textual references
     - additional_information_needed: suggestion what further info is required

Output format:
Return a single valid JSON object with the following top-level structure:

{
  "entities": [...],
  "relationships": [...],
  "ubo_analysis": {
    "ubos": [...],
    "candidates": [...],
    "notes": "..."
  },
  "ambiguities": [...]
}

Requirements:
- The JSON MUST be syntactically valid.
- Use double quotes for all keys and string values.
- Do NOT include any explanation outside of the JSON.
- Preserve person and company names exactly as they appear in the documents.
- Where the language is not English, keep the descriptions in that language.
- If information cannot be determined, omit the field or use null rather than guessing wildly.
"""


# -----------------------------------------------------------------------------
# Endpoints
# -----------------------------------------------------------------------------
@app.get("/")
def health_check():
    return {"status": "ok", "service": "kyclarity-backend"}


@app.post("/extract")
async def extract(files: List[UploadFile] = File(...)):
    """
    Nimmt ein oder mehrere Dateien entgegen, extrahiert Text (inkl. OCR) und
    ruft das LLM auf, um die KYC-Struktur als JSON zurückzugeben.
    """
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    messages = [{"role": "system", "content": FINAL_PROMPT}]

    for f in files:
        raw_data = await f.read()

        content_type = (f.content_type or "").lower()
        filename_lower = (f.filename or "").lower()

        # PDF → pdfplumber + OCR-Fallback
        if content_type == "application/pdf" or filename_lower.endswith(".pdf"):
            extraction = extract_best_text(raw_data)
            page_texts = extraction["texts"]
            method = extraction["method"]
            warnings = extraction["warnings"]

            joined_text = "\n\n---- PAGE SEPARATOR ----\n\n".join(page_texts)

            header = (
                f"Filename: {f.filename}\n"
                f"MIME type: {f.content_type}\n"
                f"Extraction method: {method}\n"
                f"Warnings: {', '.join(warnings) if warnings else 'none'}\n\n"
            )
            text_content = header + joined_text
        else:
            # Generischer Fallback: versuche, als UTF-8 Text zu dekodieren
            decoded = extract_text_from_generic_bytes(raw_data)
            logger.info(
                "Nicht-PDF-Datei '%s' (%s) mit %d Zeichen dekodiert.",
                f.filename,
                f.content_type,
                len(decoded),
            )
            text_content = (
                f"Filename: {f.filename}\n"
                f"MIME type: {f.content_type}\n\n"
                f"Content:\n{decoded}"
            )

        messages.append(
            {
                "role": "user",
                "content": text_content,
            }
        )

    # LLM-Aufruf (im Threadpool, damit der Server während langer Requests responsiv bleibt)
    try:
        def _call_openai():
            return client.chat.completions.create(
                model="gpt-5.2",
                messages=messages,
            )

        response = await run_in_threadpool(_call_openai)
    except Exception as e:
        logger.exception("Fehler beim OpenAI-Aufruf")
        raise HTTPException(
            status_code=500,
            detail=f"Error while calling OpenAI API: {type(e).__name__}: {e}",
        )

    output = response.choices[0].message.content or ""

    # Frontend erwartet einen JSON-String im Feld "json"
    return {"json": output}
