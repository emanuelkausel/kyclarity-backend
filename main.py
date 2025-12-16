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

# -----------------------------------------------------------------------------
# Logging
# -----------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -----------------------------------------------------------------------------
# FastAPI + OpenAI Client
# -----------------------------------------------------------------------------
app = FastAPI(title="KYClarity Backend", version="1.0")

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Frontend läuft extern (z.B. kyclarity.ai)
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------------------
# Hilfsfunktionen: Text-Extraktion (aus old_main.py, vereinfacht)
# -----------------------------------------------------------------------------
def extract_text_with_pdfplumber(pdf_bytes: bytes) -> List[str]:
    """
    Extrahiert pro Seite Text mit pdfplumber.
    Rückgabe: Liste von Seitentexten.
    """
    texts: List[str] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            txt = page.extract_text() or ""
            texts.append(txt)
    return texts


def extract_text_with_ocr(pdf_bytes: bytes, lang: str = "deu+eng") -> List[str]:
    """
    OCR-Fallback mit pdf2image + Tesseract.
    Rückgabe: Liste von Seitentexten.
    """
    texts: List[str] = []
    images = convert_from_bytes(pdf_bytes)
    for idx, img in enumerate(images):
        logger.info("Starte OCR für Seite %d", idx + 1)
        txt = pytesseract.image_to_string(img, lang=lang)
        texts.append(txt or "")
    return texts


def extract_best_text(pdf_bytes: bytes) -> Dict[str, Any]:
    """
    Kombiniert pdfplumber und OCR:
    - Erst pdfplumber
    - Wenn sehr wenig Text, Fallback auf OCR.
    Rückgabe: { "texts": [...], "method": str, "warnings": [...] }
    """
    plumber_texts = extract_text_with_pdfplumber(pdf_bytes)
    plumber_joined = "\n".join(plumber_texts).strip()

    result: Dict[str, Any] = {
        "texts": plumber_texts,
        "method": "pdfplumber",
        "warnings": [],
    }

    # Heuristik: wenn fast kein Text → OCR
    if len(plumber_joined) < 200:
        logger.info(
            "Wenig Text via pdfplumber gefunden (%d Zeichen) – Fallback auf OCR",
            len(plumber_joined),
        )
        ocr_texts = extract_text_with_ocr(pdf_bytes)
        result["texts"] = ocr_texts
        result["method"] = "ocr"
        result["warnings"].append(
            "pdfplumber lieferte wenig Text – OCR-Fallback verwendet."
        )
    else:
        logger.info(
            "pdfplumber hat ausreichend Text geliefert (%d Zeichen).",
            len(plumber_joined),
        )

    return result


def extract_text_from_generic_bytes(raw_data: bytes) -> str:
    """
    Fallback-Extraktion für Nicht-PDFs.
    Nimmt textähnlichen Inhalt an und decodiert als UTF-8.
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
     - roles (e.g. shareholder, director, trustee, settlor, beneficiary)
     - identifiers (e.g. registration numbers, LEI, FN, HRB, etc.)
     - any additional relevant attributes (address, notes, etc.)

2. Relationships
   - Shareholding relationships with percentages
   - Control relationships (voting rights, control contracts, trusts, nominees)
   - Management relationships (director, Geschäftsführer, CEO, board members)
   - UBO / beneficial ownership paths
   - For each relationship, include at least:
     - from (id of source entity or person)
     - to (id of target entity or person)
     - type (e.g. "shareholder", "ubo", "director", "board_member",
             "trustee", "beneficiary", "control_agreement", "other")
     - share_or_vote_percentage (if applicable, otherwise null)
     - description (short textual explanation of the relationship)

3. UBO analysis (ubo_analysis)
   - Identify all Ultimate Beneficial Owners where possible
   - For each UBO, provide:
     - the person id
     - the entities they ultimately own/control
     - the effective ownership percentage per entity (including indirect chains)
     - reasoning / key ownership paths in concise text
   - If UBOs cannot be clearly determined, explain why and list candidates.

4. Ambiguities
   - List unclear, contradictory, or incomplete pieces of information
   - For each ambiguity, provide:
     - a short description
     - which entities/relationships are affected
     - what additional information would resolve the ambiguity

Output format (VERY IMPORTANT):
Return ONLY and EXCLUSIVELY the following JSON structure, with all four
top-level keys present:

{
  "entities": [...],
  "relationships": [...],
  "ubo_analysis": {...},
  "ambiguities": [...]
}

Rules:
- The top-level value MUST be valid JSON.
- Do not wrap the JSON in backticks or markdown.
- Do not add any explanation or text outside the JSON.
- Ensure that all relationship.from and relationship.to values reference
  valid entity ids defined in the entities array.
- Consolidate information across all uploaded files.
- Apply identical logic regardless of the source language or document type
  (contracts, registers, organigrams, term sheets, etc.).
"""


# -----------------------------------------------------------------------------
# Einheitlicher Endpoint für dein Frontend (index.html)
# -----------------------------------------------------------------------------
@app.post("/extract")
async def extract(files: list[UploadFile] = File(...)):
    """
    Nimmt eine oder mehrere Dateien vom Frontend entgegen
    (FormData-Feldname: "files") und gibt einen JSON-String
    unter dem Key "json" zurück.

    Passt zu deinem index.html, das:
    - Drag & Drop / File-Input verwendet
    - einen POST auf /extract macht
    - die Response als { "json": "<JSON-String>" } erwartet.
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
            # Generischer Fallback für Text-/Sonstige Dateien
            decoded = extract_text_from_generic_bytes(raw_data)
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

    # LLM-Aufruf
    try:
        response = client.chat.completions.create(
            model="gpt-5.1",
            messages=messages,
        )
    except Exception as e:
        logger.exception("Fehler beim OpenAI-Aufruf")
        raise HTTPException(
            status_code=500,
            detail=f"Error while calling OpenAI API: {type(e).__name__}: {e}",
        )

    output = response.choices[0].message.content or ""

    # Frontend erwartet einen JSON-String im Feld "json"
    return {"json": output}
