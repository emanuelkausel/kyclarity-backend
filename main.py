import io
import os
import re
import json
import logging
from typing import List, Dict, Any, Optional, Literal

import pdfplumber
import pytesseract
from pdf2image import convert_from_bytes
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel, Field

from openai import OpenAI

# -----------------------------------------------------------------------------
# Konfiguration & Setup
# -----------------------------------------------------------------------------

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

OPENAI_MODEL_DEFAULT = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    logger.warning("OPENAI_API_KEY ist nicht gesetzt – LLM-Funktionen werden fehlschlagen.")

client = OpenAI(api_key=OPENAI_API_KEY)

app = FastAPI(title="KYC/Organigramm-Backend", version="2.1")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # ggf. einschränken
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------------------
# Pydantic-Modelle für strukturierte Outputs
# -----------------------------------------------------------------------------

class NodeAttributes(BaseModel):
    fn_or_register: Optional[str] = None
    address: Optional[str] = None
    notes: Optional[str] = None


class Node(BaseModel):
    id: str
    name: str
    type: Literal["person", "company", "foundation", "partnership", "spv", "other"]
    jurisdiction: Optional[str] = None
    legal_form: Optional[str] = None
    attributes: NodeAttributes = Field(default_factory=NodeAttributes)


class Edge(BaseModel):
    from_: str = Field(alias="from")
    to: str
    type: Literal[
        "shareholder",
        "ubo",
        "foundation_board",
        "stifter",
        "kommanditist",
        "komplementaer",
        "managing_director",
        "project",
        "other",
    ]
    percentage: Optional[float] = None
    notes: Optional[str] = None

    class Config:
        allow_population_by_field_name = True


class GraphResult(BaseModel):
    nodes: List[Node]
    edges: List[Edge]


class FileResult(BaseModel):
    filename: str
    mode: Literal["generic", "organigram"]
    extracted_text: Optional[str] = None
    graph: Optional[GraphResult] = None
    warnings: List[str] = Field(default_factory=list)


class ProcessResponse(BaseModel):
    results: List[FileResult]


# -----------------------------------------------------------------------------
# Hilfsfunktionen: PDF-Extraktion
# -----------------------------------------------------------------------------

def extract_text_with_pdfplumber(pdf_bytes: bytes) -> List[str]:
    """Extrahiere pro Seite Text mit pdfplumber."""
    texts: List[str] = []
    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        for page in pdf.pages:
            txt = page.extract_text() or ""
            texts.append(txt)
    return texts


def extract_text_with_ocr(pdf_bytes: bytes, lang: str = "deu+eng") -> List[str]:
    """OCR-Fallback mit pdf2image + Tesseract."""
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
    - Wenn zu wenig Text, OCR als Fallback.
    """
    plumber_texts = extract_text_with_pdfplumber(pdf_bytes)
    plumber_joined = "\n".join(plumber_texts).strip()

    result = {
        "texts": plumber_texts,
        "method": "pdfplumber",
        "warnings": [],
    }

    # Heuristik: Wenn nahezu nichts extrahiert wurde, auf OCR umschalten
    if len(plumber_joined) < 200:
        logger.info("Wenig Text via pdfplumber gefunden (%d Zeichen) – Fallback auf OCR", len(plumber_joined))
        ocr_texts = extract_text_with_ocr(pdf_bytes)
        result["texts"] = ocr_texts
        result["method"] = "ocr"
        result["warnings"].append("pdfplumber lieferte wenig Text – OCR-Fallback verwendet.")
    else:
        logger.info("pdfplumber hat ausreichend Text geliefert (%d Zeichen).", len(plumber_joined))

    return result


# -----------------------------------------------------------------------------
# Hilfsfunktionen: einfache Heuristiken für Organigramme
# -----------------------------------------------------------------------------

COMPANY_PATTERN = re.compile(
    r"\b([A-ZÄÖÜ][A-Za-zÄÖÜäöüß0-9&\.\- ]+\s(?:GmbH|AG|KG|KGaA|S\.à r\.l\.|S\.à r\. l\.|SCS|Privatstiftung))\b"
)

PERCENT_PATTERN = re.compile(r"\b(\d{1,3}(?:,\d{1,2})?)\s*%\b")


def find_company_candidates(text: str) -> List[str]:
    matches = COMPANY_PATTERN.findall(text)
    return sorted(set(m.strip() for m in matches if m.strip()))


def find_percentages(text: str) -> List[str]:
    matches = PERCENT_PATTERN.findall(text)
    return sorted(set(m.strip() for m in matches if m.strip()))


def detect_mode_auto(texts: List[str]) -> str:
    """
    Versucht automatisch zu entscheiden, ob ein Dokument ein Organigramm ist.
    Heuristik:
    - viele Gesellschaftsnamen (GmbH, AG, KG, S.à r.l., Privatstiftung etc.)
    - und mehrere Prozentangaben.
    """
    raw_text = "\n".join(texts)
    companies = find_company_candidates(raw_text)
    percentages = find_percentages(raw_text)

    num_companies = len(companies)
    num_perc = len(percentages)

    logger.info(
        "Auto-Detection: %d Gesellschaftsnamen, %d Prozentangaben gefunden.",
        num_companies,
        num_perc,
    )

    # Schwellwerte können angepasst werden
    if num_companies >= 5 and num_perc >= 3:
        return "organigram"
    return "generic"


# -----------------------------------------------------------------------------
# LLM-Aufruf für Organigramm-Analyse
# -----------------------------------------------------------------------------

def call_llm_for_organigram(
    raw_text: str,
    companies: List[str],
    percentages: List[str],
    model: str = OPENAI_MODEL_DEFAULT,
) -> Dict[str, Any]:
    """
    Ruft das LLM auf, um aus dem Rohtext ein Graph-JSON (nodes/edges) zu erzeugen.
    Erwartet reinen JSON-Output.
    """
    if not OPENAI_API_KEY:
        raise RuntimeError("OPENAI_API_KEY ist nicht gesetzt – LLM-Aufruf nicht möglich.")

    companies_str = "\n".join(f"- {c}" for c in companies) if companies else "- (keine explizit erkannt)"
    percentages_str = "\n".join(f"- {p} %" for p in percentages) if percentages else "- (keine explizit erkannt)"

    system_message = (
        "Du bist ein Assistent, der aus Unternehmensorganigrammen Beteiligungsstrukturen extrahiert. "
        "Du lieferst ausschließlich strukturiertes JSON nach einem vorgegebenen Schema."
    )

    user_message = f"""
Ich gebe dir den Rohtext einer oder mehrerer Organigramm-Seiten (z.B. aus einer PDF).

ROHTEXT (ggf. mehrere Seiten, teilweise unstrukturiert):
\"\"\"{raw_text}\"\"\"

AUS DEM TEXT ERKANNT:
Gesellschaftsnamen (Heuristik):
{companies_str}

Prozentangaben (Heuristik):
{percentages_str}

AUFGABE:
1. Erkenne alle relevanten Gesellschaften/Personen/Stiftungen und baue daraus eine Liste von 'nodes'.
2. Erkenne alle Beteiligungs- und Kontrollbeziehungen (inkl. UBOs, Stifter, Komplementär, Kommanditist etc.) und baue daraus 'edges'.
3. Gib das Ergebnis als JSON mit GENAU folgendem Schema zurück:

{{
  "nodes": [
    {{
      "id": "string (eindeutig, z.B. technisch generiert, keine Leerzeichen)",
      "name": "string (Originalname aus dem Organigramm)",
      "type": "person|company|foundation|partnership|spv|other",
      "jurisdiction": "string|null",
      "legal_form": "string|null",
      "attributes": {{
        "fn_or_register": "string|null",
        "address": "string|null",
        "notes": "string|null"
      }}
    }}
  ],
  "edges": [
    {{
      "from": "node.id",
      "to": "node.id",
      "type": "shareholder|ubo|foundation_board|stifter|kommanditist|komplementaer|managing_director|project|other",
      "percentage": number|null,
      "notes": "string|null"
    }}
  ]
}}

WICHTIG:
- Gib AUSSCHLIESSLICH gültiges JSON zurück (ohne Kommentare, ohne erklärenden Text).
- Alle 'from' und 'to'-Felder müssen auf existierende 'id'-Werte aus 'nodes' verweisen.
- 'percentage' als Zahl mit Punkt als Dezimaltrenner (z.B. 37.5), nicht als String.
"""

    response = client.chat.completions.create(
        model=model,
        temperature=0.0,
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_message},
        ],
    )

    content = response.choices[0].message.content
    logger.debug("LLM-Rohantwort: %s", content)

    # Nur JSON extrahieren
    try:
        parsed = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if not match:
            raise
        parsed = json.loads(match.group(0))

    return parsed


def analyze_organigram(texts: List[str]) -> GraphResult:
    """
    Nimmt eine Liste von Seitentexten und erzeugt ein GraphResult (nodes/edges).
    """
    raw_text = "\n\n---- PAGE SEP ----\n\n".join(texts)
    companies = find_company_candidates(raw_text)
    percentages = find_percentages(raw_text)

    llm_result = call_llm_for_organigram(raw_text, companies, percentages)

    graph = GraphResult(**llm_result)
    return graph


# -----------------------------------------------------------------------------
# API-Endpunkte
# -----------------------------------------------------------------------------

@app.post("/process", response_model=ProcessResponse)
async def process_documents(
    files: List[UploadFile] = File(..., description="Eine oder mehrere PDF-Dateien"),
    mode: Literal["generic", "organigram", "auto"] = Form(
        "auto",
        description="Verarbeitungsmodus: 'generic', 'organigram' oder 'auto' (automatische Erkennung)",
    ),
):
    """
    Haupt-Endpunkt.
    - Unterstützt mehrere Dateien (Drag & Drop).
    - mode='generic': gibt extrahierten Text zurück.
    - mode='organigram': baut zusätzlich ein Graph-JSON (nodes/edges) über das LLM.
    - mode='auto': entscheidet pro Datei heuristisch zwischen 'generic' und 'organigram'.
    """
    if not files:
        raise HTTPException(status_code=400, detail="Es wurden keine Dateien hochgeladen.")

    results: List[FileResult] = []

    for upload in files:
        if not upload.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail=f"Nur PDF-Dateien werden unterstützt: {upload.filename}")

        pdf_bytes = await upload.read()
        extraction = extract_best_text(pdf_bytes)
        texts = extraction["texts"]
        method = extraction["method"]
        warnings = extraction["warnings"]

        logger.info(
            "Datei '%s' verarbeitet mit Methode '%s', %d Seiten.",
            upload.filename,
            method,
            len(texts),
        )

        extracted_text_joined = "\n\n---- PAGE SEP ----\n\n".join(texts)

        # Effektiven Modus bestimmen
        if mode == "auto":
            effective_mode = detect_mode_auto(texts)
            warnings.append(
                f"Auto-Modus hat '{effective_mode}' gewählt "
                f"(basierend auf Gesellschaftsnamen/Prozentangaben)."
            )
        else:
            effective_mode = mode

        file_result = FileResult(
            filename=upload.filename,
            mode=effective_mode,
            extracted_text=extracted_text_joined if effective_mode == "generic" else None,
            graph=None,
            warnings=warnings.copy(),
        )

        if effective_mode == "organigram":
            try:
                graph = analyze_organigram(texts)
                file_result.graph = graph
                # Rohtext trotzdem mitsenden
                file_result.extracted_text = extracted_text_joined
            except Exception as e:
                logger.exception("Fehler bei der Organigramm-Analyse für '%s'.", upload.filename)
                file_result.warnings.append(
                    f"Fehler bei der Organigramm-Analyse: {type(e).__name__}: {e}"
                )

        results.append(file_result)

    return JSONResponse(
        status_code=200,
        content=ProcessResponse(results=results).model_dump(by_alias=True),
    )


@app.get("/", response_class=HTMLResponse)
def index():
    """
    Einfaches Drag-and-Drop-Frontend.
    - Mehrere PDFs per Drag & Drop hochladen
    - Moduswahl: auto/generic/organigram
    """
    html = """
<!DOCTYPE html>
<html lang="de">
<head>
  <meta charset="UTF-8" />
  <title>PDF Organigramm-Parser</title>
  <style>
    body { font-family: system-ui, sans-serif; margin: 40px; }
    #dropzone {
      border: 2px dashed #999;
      border-radius: 8px;
      padding: 40px;
      text-align: center;
      color: #666;
      margin-bottom: 20px;
    }
    #dropzone.dragover {
      border-color: #333;
      color: #333;
      background: #f5f5f5;
    }
    #files-list { margin: 10px 0; font-size: 14px; }
    pre {
      background: #f7f7f7;
      padding: 12px;
      border-radius: 6px;
      max-height: 400px;
      overflow: auto;
      font-size: 12px;
    }
  </style>
</head>
<body>
  <h1>PDF Organigramm-Parser</h1>
  <p>Lade eine oder mehrere PDF-Dateien hoch. Standardmodus ist <strong>auto</strong> (automatische Erkennung).</p>

  <label for="mode">Modus:</label>
  <select id="mode">
    <option value="auto" selected>auto (empfohlen)</option>
    <option value="organigram">organigram (Graph-Erkennung erzwingen)</option>
    <option value="generic">generic (nur Text-OCR)</option>
  </select>

  <div id="dropzone">
    Dateien hierher ziehen oder klicken, um auszuwählen.
    <br /><br />
    <input type="file" id="fileInput" multiple accept="application/pdf" style="display:none;" />
    <button id="browseBtn" type="button">Dateien auswählen</button>
    <div id="files-list"></div>
  </div>

  <button id="uploadBtn" type="button">Upload & Verarbeiten</button>

  <h2>Antwort</h2>
  <pre id="response"></pre>

  <script>
    const dropzone = document.getElementById('dropzone');
    const fileInput = document.getElementById('fileInput');
    const browseBtn = document.getElementById('browseBtn');
    const uploadBtn = document.getElementById('uploadBtn');
    const filesList = document.getElementById('files-list');
    const responsePre = document.getElementById('response');
    const modeSelect = document.getElementById('mode');

    let currentFiles = [];

    function refreshFileList() {
      if (!currentFiles.length) {
        filesList.textContent = 'Keine Dateien ausgewählt.';
        return;
      }
      filesList.textContent = currentFiles.map(f => f.name).join(', ');
    }

    browseBtn.addEventListener('click', () => fileInput.click());

    fileInput.addEventListener('change', (e) => {
      currentFiles = Array.from(e.target.files || []);
      refreshFileList();
    });

    dropzone.addEventListener('dragover', (e) => {
      e.preventDefault();
      dropzone.classList.add('dragover');
    });

    dropzone.addEventListener('dragleave', (e) => {
      e.preventDefault();
      dropzone.classList.remove('dragover');
    });

    dropzone.addEventListener('drop', (e) => {
      e.preventDefault();
      dropzone.classList.remove('dragover');
      const dtFiles = e.dataTransfer.files;
      if (dtFiles && dtFiles.length) {
        currentFiles = Array.from(dtFiles);
        refreshFileList();
      }
    });

    uploadBtn.addEventListener('click', async () => {
      if (!currentFiles.length) {
        alert('Bitte zuerst PDF-Dateien auswählen.');
        return;
      }

      const formData = new FormData();
      currentFiles.forEach(f => formData.append('files', f));
      formData.append('mode', modeSelect.value);

      responsePre.textContent = 'Lade hoch und verarbeite...';

      try {
        const res = await fetch('/process', {
          method: 'POST',
          body: formData
        });

        const data = await res.json();
        responsePre.textContent = JSON.stringify(data, null, 2);
      } catch (err) {
        console.error(err);
        responsePre.textContent = 'Fehler: ' + err;
      }
    });

    refreshFileList();
  </script>
</body>
</html>
    """
    return HTMLResponse(content=html)


@app.get("/health")
def health():
    return {"status": "ok"}


# -----------------------------------------------------------------------------
# Lokaler Start (z.B. `python main.py`)
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=int(os.getenv("PORT", "8000")),
        reload=True,
    )
