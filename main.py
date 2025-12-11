import os
import io
import json
import time
import logging
from typing import Dict, Any, List
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

import pdfplumber
import pytesseract
from dotenv import load_dotenv
from openai import OpenAI
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

# --------------------------------------------------------------------
# Logging / Grundkonfiguration
# --------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
)
logger = logging.getLogger(__name__)

# Pfad zu Tesseract (ggf. anpassen, falls `which tesseract` etwas anderes ergibt)
pytesseract.pytesseract.tesseract_cmd = "/opt/homebrew/bin/tesseract"

# .env laden (für OPENAI_API_KEY etc.)
load_dotenv()

# OpenAI-Client initialisieren
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI()

# CORS-Konfiguration (bei Bedarf anpassen)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # in Produktion einschränken!
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ThreadPool für OCR (parallele Verarbeitung)
ocr_executor = ThreadPoolExecutor(max_workers=4)

# Simpler OCR-Cache (In-Memory)
OCR_CACHE: Dict[str, str] = {}
ocr_cache_lock = Lock()

# --------------------------------------------------------------------
# Hilfsfunktionen
# --------------------------------------------------------------------


def compute_file_key(upload_file: UploadFile) -> str:
    """
    Erzeugt einen einfachen Schlüssel für eine Datei, basierend auf Name + Größe.
    Eignet sich für ein simples OCR-Caching.
    """
    try:
        f = upload_file.file
        current_pos = f.tell()
        f.seek(0, os.SEEK_END)
        size = f.tell()
        f.seek(current_pos, os.SEEK_SET)
    except Exception:
        size = -1
    return f"{upload_file.filename}:{size}"


def ocr_pdf_to_text(file: UploadFile, lang: str = "deu") -> str:
    """
    Liest ein (ggf. gescanntes) PDF und extrahiert Text per OCR.
    Nutzt pdfplumber + pytesseract.
    """
    key = compute_file_key(file)
    with ocr_cache_lock:
        if key in OCR_CACHE:
            logger.info("OCR-Cache-Hit für %s", file.filename)
            return OCR_CACHE[key]

    logger.info("Starte OCR für %s", file.filename)
    start = time.time()

    text_chunks: List[str] = []
    try:
        data = file.file.read()
        if not data:
            logger.warning("Leere Datei: %s", file.filename)
            return ""

        with pdfplumber.open(io.BytesIO(data)) as pdf:
            for page_number, page in enumerate(pdf.pages, start=1):
                logger.info("Verarbeite Seite %d von %s", page_number, file.filename)
                try:
                    page_image = page.to_image(resolution=300)
                    pil_image = page_image.original
                    page_text = pytesseract.image_to_string(pil_image, lang=lang)
                    text_chunks.append(page_text)
                except Exception as e:
                    logger.exception("Fehler beim OCR einer Seite in %s: %s", file.filename, e)
                    continue

        total_text = "\n".join(text_chunks)
    finally:
        file.file.seek(0)

    end = time.time()
    logger.info("OCR für %s beendet (%.2f Sekunden)", file.filename, end - start)

    with ocr_cache_lock:
        OCR_CACHE[key] = total_text

    return total_text


def extract_text_from_file(file: UploadFile, lang: str = "deu") -> str:
    """
    Wrapper, um je nach Dateityp evtl. unterschiedliche Verarbeitung zu machen.
    Aktuell: Annahme PDF + OCR.
    """
    filename = file.filename or ""
    ext = os.path.splitext(filename)[1].lower()

    if ext == ".pdf":
        return ocr_pdf_to_text(file, lang=lang)

    logger.warning("Unbekannte Dateiendung %s, versuche generische OCR", ext)
    return ocr_pdf_to_text(file, lang=lang)


# --------------------------------------------------------------------
# LLM-gestützte Extraktion von Entities
# --------------------------------------------------------------------


def build_extraction_prompt(full_text: str) -> str:
    """
    Baut den Prompt, der an das LLM geschickt wird, um Firmen, Personen, Beteiligungen etc. zu extrahieren.
    """
    instruction = """
Lies den folgenden Text und extrahiere:
- Firmen/Gesellschaften
- Personen
- Beteiligungsstrukturen (Ownership)

Gib die Antwort NUR als validen JSON-Block im folgenden Format zurück:

{
  "companies": [
    {
      "id": "unique_id_company_1",
      "name": "Firmenname",
      "legal_form": "Rechtsform",
      "country": "Länder-Code oder Name"
    }
  ],
  "persons": [
    {
      "id": "unique_id_person_1",
      "name": "Personenname",
      "role": "Funktion oder Rolle"
    }
  ],
  "ownerships": [
    {
      "from": "entity_id",
      "to": "entity_id",
      "percentage": 50.0
    }
  ]
}

- Nutze sinnvolle IDs (z.B. "company_1", "person_1", etc.).
- Prozentsätze immer als Zahl (Float).
- Falls etwas nicht eindeutig ist, schätze plausibel und dokumentiere es über zusätzliche Felder "notes" bei Bedarf.
- KEINE zusätzlichen Felder auf oberster Ebene, nur "companies", "persons", "ownerships".
"""
    prompt = instruction + "\n\n--- TEXT BEGINNT ---\n" + full_text + "\n--- TEXT ENDE ---"
    return prompt


def call_llm_for_extraction(text: str) -> Dict[str, Any]:
    """
    Ruft das LLM auf, um Entities im JSON-Format zu extrahieren.
    """
    prompt = build_extraction_prompt(text)

    logger.info("Sende Text an LLM für Extraktion (Länge: %d Zeichen)", len(text))

    try:
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {
                    "role": "system",
                    "content": "Du bist ein Assistent, der strukturierte Unternehmensdaten extrahiert.",
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            temperature=0.1,
            max_tokens=4000,
        )
    except Exception as e:
        logger.exception("Fehler beim LLM-Aufruf: %s", e)
        raise HTTPException(status_code=500, detail="Fehler beim LLM-Aufruf.")

    content = response.choices[0].message.content.strip()

    if content.startswith("```"):
        content = content.strip("`")
        if content.lower().startswith("json"):
            content = content[4:].lstrip()

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as e:
        logger.exception("Konnte LLM-Antwort nicht als JSON parsen: %s", e)
        raise HTTPException(status_code=500, detail="Fehler beim Parsen der LLM-Antwort (kein valides JSON).")

    for key in ("companies", "persons", "ownerships"):
        if key not in parsed or not isinstance(parsed[key], list):
            parsed[key] = []

    return parsed


# --------------------------------------------------------------------
# Normalisierung / Zusammenführen von Entities
# --------------------------------------------------------------------


def normalize_name(name: str) -> str:
    """
    Vereinfache / normalisiere einen Namen, z.B.:
    - lowercasing
    - Trim von Leerzeichen
    - Entfernen typischer Zusätze, die nicht für den Vergleich relevant sind
    """
    if not name:
        return ""

    n = name.strip().lower()
    for suffix in [" gmbh", " ag", " ltd.", " ltd", " s.r.o.", " s.r.o", " inc.", " inc"]:
        if n.endswith(suffix):
            n = n[: -len(suffix)]
    return n


def merge_entities(entities: Dict[str, Any]) -> Dict[str, Any]:
    """
    Führt Firmen/Personen mit ähnlichen Namen zusammen.
    """
    companies = entities.get("companies", [])
    persons = entities.get("persons", [])
    ownerships = entities.get("ownerships", [])

    norm_company_map: Dict[str, str] = {}
    company_by_id: Dict[str, Dict[str, Any]] = {}

    for c in companies:
        cid = c.get("id")
        name = c.get("name", "")
        if not cid or not name:
            continue
        norm = normalize_name(name)
        if norm in norm_company_map:
            old_id = norm_company_map[norm]
            for o in ownerships:
                if o.get("from") == cid:
                    o["from"] = old_id
                if o.get("to") == cid:
                    o["to"] = old_id
        else:
            norm_company_map[norm] = cid
            company_by_id[cid] = c

    merged_companies = list(company_by_id.values())

    norm_person_map: Dict[str, str] = {}
    person_by_id: Dict[str, Dict[str, Any]] = {}

    for p in persons:
        pid = p.get("id")
        name = p.get("name", "")
        if not pid or not name:
            continue
        norm = normalize_name(name)
        if norm in norm_person_map:
            old_id = norm_person_map[norm]
            for o in ownerships:
                if o.get("from") == pid:
                    o["from"] = old_id
                if o.get("to") == pid:
                    o["to"] = old_id
        else:
            norm_person_map[norm] = pid
            person_by_id[pid] = p

    merged_persons = list(person_by_id.values())

    return {
        "companies": merged_companies,
        "persons": merged_persons,
        "ownerships": ownerships,
    }


# --------------------------------------------------------------------
# Graphaufbau und UBO-Berechnung
# --------------------------------------------------------------------


def build_graph(entities: Dict[str, Any]) -> Dict[str, Any]:
    """
    Baut aus den Entities einen einfachen Graphen:
    - nodes: Liste von Entities (Firmen/Personen)
    - edges: Ownership-Beziehungen
    """
    companies = entities.get("companies", [])
    persons = entities.get("persons", [])
    ownerships = entities.get("ownerships", [])

    nodes = []
    edges = []

    for c in companies:
        nodes.append(
            {
                "id": c.get("id"),
                "label": c.get("name"),
                "type": "company",
                "legal_form": c.get("legal_form"),
                "country": c.get("country"),
            }
        )

    for p in persons:
        nodes.append(
            {
                "id": p.get("id"),
                "label": p.get("name"),
                "type": "person",
                "role": p.get("role"),
            }
        )

    for o in ownerships:
        edges.append(
            {
                "from": o.get("from"),
                "to": o.get("to"),
                "percentage": o.get("percentage"),
            }
        )

    return {"nodes": nodes, "edges": edges}


def compute_ubo_paths(graph: Dict[str, Any], threshold: float = 25.0) -> List[Dict[str, Any]]:
    """
    Berechnet vereinfachte UBO-Informationen.

    - Es werden direkt und indirekt gehaltene Beteiligungen entlang der Ketten aggregiert.
    - threshold: minimale Gesamtbeteiligung (in Prozent), um als UBO zu gelten.
    """
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])

    outgoing: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    incoming: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for e in edges:
        frm = e.get("from")
        to = e.get("to")
        pct = e.get("percentage") or 0
        if frm and to and pct:
            outgoing[frm].append({"to": to, "percentage": pct})
            incoming[to].append({"from": frm, "percentage": pct})

    node_by_id = {n["id"]: n for n in nodes if "id" in n}

    companies = [n for n in nodes if n.get("type") == "company"]
    persons = [n for n in nodes if n.get("type") == "person"]

    ubo_results: List[Dict[str, Any]] = []

    for company_node in companies:
        company_id = company_node["id"]
        company_name = company_node["label"]

        contributions: Dict[str, float] = defaultdict(float)
        paths: Dict[str, List[List[str]]] = defaultdict(list)

        stack: List[tuple] = []

        for e in incoming.get(company_id, []):
            frm = e["from"]
            pct = e["percentage"]
            stack.append((frm, pct, [frm, company_id]))

        while stack:
            current_id, current_pct, path = stack.pop()

            if current_id in [p["id"] for p in persons]:
                contributions[current_id] += current_pct
                paths[current_id].append(path)
                continue

            for e in incoming.get(current_id, []):
                frm = e["from"]
                pct = e["percentage"]
                combined_pct = (pct / 100.0) * current_pct

                if combined_pct < 0.01:
                    continue

                new_path = [frm] + path
                stack.append((frm, combined_pct, new_path))

        ubos_for_company: List[Dict[str, Any]] = []
        for person_id, total_pct in contributions.items():
            if total_pct * 100.0 >= threshold:
                person_node = node_by_id.get(person_id)
                ubos_for_company.append(
                    {
                        "person_id": person_id,
                        "person": person_node["label"] if person_node else person_id,
                        "ownership_percentage": round(total_pct * 100.0, 2),
                        "paths": [
                            " -> ".join(node_by_id.get(nid, {"label": nid})["label"] for nid in path)
                            for path in paths[person_id]
                        ],
                    }
                )

        if ubos_for_company:
            ubo_results.append(
                {
                    "company_id": company_id,
                    "company": company_name,
                    "ubos": sorted(ubos_for_company, key=lambda x: x["ownership_percentage"], reverse=True),
                }
            )
        else:
            ubo_results.append(
                {
                    "company_id": company_id,
                    "company": company_name,
                    "ubos": [],
                }
            )

    return ubo_results


def detect_conflicts(graph: Dict[str, Any]) -> Dict[str, Any]:
    """
    Sucht nach einfachen Konflikten, z.B.:
    - Zyklen im Beteiligungsgraphen
    - Mehrfachkanten zwischen denselben Knoten mit unterschiedlichen Prozenten
    """
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])

    node_ids = {n["id"] for n in nodes if "id" in n}

    adjacency: Dict[str, List[str]] = defaultdict(list)
    for e in edges:
        frm = e.get("from")
        to = e.get("to")
        if frm and to:
            adjacency[frm].append(to)

    visited = {}
    cycles: List[List[str]] = []

    def dfs(node_id: str, path: List[str]):
        visited[node_id] = "visiting"
        path.append(node_id)

        for neigh in adjacency.get(node_id, []):
            if visited.get(neigh) == "visiting":
                cycle_start_index = path.index(neigh)
                cycles.append(path[cycle_start_index:] + [neigh])
            elif visited.get(neigh) != "visited":
                dfs(neigh, path.copy())

        visited[node_id] = "visited"

    for nid in node_ids:
        if visited.get(nid) is None:
            dfs(nid, [])

    edge_map: Dict[tuple, List[float]] = defaultdict(list)
    for e in edges:
        key = (e.get("from"), e.get("to"))
        pct = e.get("percentage")
        if key[0] and key[1] and pct is not None:
            edge_map[key].append(pct)

    multi_edges_conflicts = []
    for (frm, to), pcts in edge_map.items():
        unique_pcts = sorted(set(pcts))
        if len(unique_pcts) > 1:
            multi_edges_conflicts.append(
                {
                    "from": frm,
                    "to": to,
                    "percentages": unique_pcts,
                }
            )

    return {
        "cycles": cycles,
        "multi_edges": multi_edges_conflicts,
    }


# --------------------------------------------------------------------
# Mermaid-Export (Text)
# --------------------------------------------------------------------


def build_mermaid(graph: Dict[str, Any]) -> str:
    """
    Erstellt eine Mermaid-Definition in einfacher Form:

    graph TD
      A["Firma A"] -->|50%| B["Firma B"]
      P["Person X"] -->|100%| A
    """
    nodes = graph.get("nodes", [])
    edges = graph.get("edges", [])

    lines = ["graph TD"]

    label_to_id: Dict[str, str] = {}
    counter = 1

    for n in nodes:
        nid = n.get("id")
        label = n.get("label", "Unbekannt")
        if not nid:
            nid = f"node_{counter}"
            counter += 1
        mid = f"n{counter}"
        counter += 1
        label_to_id[label] = mid

        if n.get("type") == "company":
            display = f"{label} ({n.get('legal_form', '')}, {n.get('country', '')})"
        else:
            display = f"{label} ({n.get('role')})"

        lines.append(f'    {mid}["{display}"]')

    for edge in edges:
        frm = edge.get("from")
        to = edge.get("to")
        pct = edge.get("percentage")
        if not frm or not to:
            continue

        from_id = label_to_id.get(frm)
        to_id = label_to_id.get(to)

        if not from_id or not to_id:
            continue

        label = f"{pct}%" if pct is not None else ""
        if label:
            lines.append(f'    {from_id} -->|"{label}"| {to_id}')
        else:
            lines.append(f"    {from_id} --> {to_id}")

    return "\n".join(lines)


# --------------------------------------------------------------------
# Export: PDF-Report und JSON-Analyse
# --------------------------------------------------------------------


def build_pdf(documents, graph, ubo_analysis) -> io.BytesIO:
    """
    Einfache PDF-Ausgabe mit Textübersicht (Report).
    """
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)

    width, height = A4
    margin = 40
    y = height - margin

    c.setFont("Helvetica-Bold", 16)
    c.drawString(margin, y, "KYC-Strukturreport")
    y -= 30

    c.setFont("Helvetica", 10)
    c.drawString(margin, y, "Dokumente:")
    y -= 15
    for doc in documents:
        c.drawString(margin + 20, y, f"- {doc['filename']}")
        y -= 12

    y -= 10
    c.drawString(margin, y, "Gesellschaften:")
    y -= 15
    for n in graph.get("nodes", []):
        if n.get("type") == "company":
            c.drawString(
                margin + 20,
                y,
                f"- {n['label']} ({n.get('legal_form')}, {n.get('country')})",
            )
            y -= 12

    y -= 10
    c.drawString(margin, y, "Personen:")
    y -= 15
    for n in graph.get("nodes", []):
        if n.get("type") == "person":
            c.drawString(margin + 20, y, f"- {n['label']} ({n.get('role')})")
            y -= 12

    y -= 10
    c.drawString(margin, y, "Beteiligungen:")
    y -= 15
    for e in graph.get("edges", []):
        c.drawString(margin + 20, y, f"- {e['from']} -> {e['to']} ({e.get('percentage')}%)")
        y -= 12

    y -= 10
    c.drawString(margin, y, "UBO-Analyse:")
    y -= 15
    for entry in ubo_analysis or []:
        c.drawString(margin + 20, y, f"Gesellschaft: {entry['company']}")
        y -= 12
        if entry["ubos"]:
            for u in entry["ubos"]:
                c.drawString(margin + 40, y, f"- {u['person']}: {u['ownership_percentage']}%")
                y -= 12
        else:
            c.drawString(margin + 40, y, "- Keine UBOs ≥ Threshold gefunden")
            y -= 12

    c.showPage()
    c.save()
    buf.seek(0)
    return buf


# --------------------------------------------------------------------
# Gesamtorchestrierung: Dokumente -> Text -> Entities -> Graph -> UBO
# --------------------------------------------------------------------


def process_documents(
    files: List[UploadFile],
    threshold: float = 25.0,
    ocr_lang: str = "deu",
) -> Dict[str, Any]:
    """
    Hauptfunktion:
    - OCR / Textextraktion
    - LLM-Extraktion
    - Merge Entities
    - Graphaufbau
    - UBO-Berechnung
    - Konflikterkennung
    - Mermaid-Text
    """
    if not files:
        raise HTTPException(status_code=400, detail="Keine Dateien übergeben.")

    start = time.time()

    docs_meta = [{"filename": f.filename} for f in files]

    futures = []
    for f in files:
        futures.append(ocr_executor.submit(extract_text_from_file, f, ocr_lang))

    texts = []
    for fut in futures:
        try:
            t = fut.result()
            texts.append(t)
        except Exception as e:
            logger.exception("Fehler bei der Textextraktion: %s", e)
            texts.append("")

    combined_text = "\n\n".join(texts)

    extracted = call_llm_for_extraction(combined_text)

    merged_entities = merge_entities(extracted)

    graph = build_graph(merged_entities)

    ubo_results = compute_ubo_paths(graph, threshold=threshold)

    conflicts = detect_conflicts(graph)

    mermaid_text = build_mermaid(graph)

    end = time.time()
    processing_time = end - start

    return {
        "documents": docs_meta,
        "raw_entities": extracted,
        "entities": merged_entities,
        "graph": graph,
        "ubo_analysis": ubo_results,
        "conflicts": conflicts,
        "mermaid": mermaid_text,
        "meta": {
            "processing_seconds": round(processing_time, 2),
            "document_count": len(files),
            "threshold": threshold,
            "ocr_lang": ocr_lang,
        },
    }


# --------------------------------------------------------------------
# FastAPI-Endpunkte
# --------------------------------------------------------------------


@app.post("/upload")
async def upload_files(
    files: List[UploadFile] = File(...),
    threshold: float = 25.0,
    ocr_lang: str = "deu",
):
    """
    Einfache Upload-Route:
    - ein oder mehrere Dokumente hochladen (mehrere PDFs einfach ins Feld ziehen)
    - threshold: Mindestbeteiligung für UBO in Prozent
    - ocr_lang: OCR-Sprache für pytesseract
    """
    if not files:
        raise HTTPException(status_code=400, detail="Keine Dateien übergeben.")

    try:
        result = process_documents(files, threshold=threshold, ocr_lang=ocr_lang)
        return {
            "documents": result["documents"],
            "entities": result["entities"],
            "graph": result["graph"],
            "ubo_analysis": result["ubo_analysis"],
            "conflicts": result["conflicts"],
            "mermaid": result["mermaid"],
            "meta": result["meta"],
        }
    except HTTPException:
        raise
    except Exception:
        logger.exception("Fehler im /upload Endpoint.")
        raise HTTPException(status_code=500, detail="Interner Fehler bei der Dokumentverarbeitung.")


@app.post("/upload/graph")
async def upload_and_get_graph(
    files: List[UploadFile] = File(...),
    threshold: float = 25.0,
    ocr_lang: str = "deu",
):
    """
    Liefert nur die Graph-Struktur (Nodes/Edges) plus UBO-Infos als JSON.
    """
    if not files:
        raise HTTPException(status_code=400, detail="Keine Dateien übergeben.")
    try:
        result = process_documents(files, threshold=threshold, ocr_lang=ocr_lang)
        return {
            "graph": result["graph"],
            "ubo_analysis": result["ubo_analysis"],
            "conflicts": result["conflicts"],
        }
    except HTTPException:
        raise
    except Exception:
        logger.exception("Fehler im /upload/graph Endpoint.")
        raise HTTPException(status_code=500, detail="Interner Fehler bei der Graph-Erstellung.")


@app.post("/upload/report/pdf")
async def upload_and_get_pdf_report(
    files: List[UploadFile] = File(...),
    threshold: float = 25.0,
    ocr_lang: str = "deu",
):
    """
    Liefert den PDF-Report als einzelne Datei.
    """
    if not files:
        raise HTTPException(status_code=400, detail="Keine Dateien übergeben.")
    try:
        result = process_documents(files, threshold=threshold, ocr_lang=ocr_lang)
        pdf_buf = build_pdf(result["documents"], result["graph"], result["ubo_analysis"])
        return StreamingResponse(
            pdf_buf,
            media_type="application/pdf",
            headers={"Content-Disposition": 'attachment; filename="kyc_report.pdf"'},
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Fehler im /upload/report/pdf Endpoint.")
        raise HTTPException(status_code=500, detail="Interner Fehler bei der PDF-Erstellung.")


@app.post("/upload/analysis/json")
async def upload_and_get_analysis_json(
    files: List[UploadFile] = File(...),
    threshold: float = 25.0,
    ocr_lang: str = "deu",
):
    """
    Liefert nur die Analyse als JSON-Datei (analysis.json).
    """
    if not files:
        raise HTTPException(status_code=400, detail="Keine Dateien übergeben.")
    try:
        result = process_documents(files, threshold=threshold, ocr_lang=ocr_lang)
        analysis_payload = {
            "documents": result["documents"],
            "entities": result["entities"],
            "graph": result["graph"],
            "ubo_analysis": result["ubo_analysis"],
            "conflicts": result["conflicts"],
        }
        data = json.dumps(analysis_payload, indent=2, ensure_ascii=False).encode("utf-8")
        buf = io.BytesIO(data)
        buf.seek(0)
        return StreamingResponse(
            buf,
            media_type="application/json",
            headers={"Content-Disposition": 'attachment; filename="analysis.json"'},
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Fehler im /upload/analysis/json Endpoint.")
        raise HTTPException(status_code=500, detail="Interner Fehler bei der JSON-Analyse.")


@app.post("/upload/structure/mermaid")
async def upload_and_get_mermaid(
    files: List[UploadFile] = File(...),
    threshold: float = 25.0,
    ocr_lang: str = "deu",
):
    """
    Liefert nur die Mermaid-Definition (als .mmd-Datei).
    """
    if not files:
        raise HTTPException(status_code=400, detail="Keine Dateien übergeben.")
    try:
        result = process_documents(files, threshold=threshold, ocr_lang=ocr_lang)
        mermaid_text = result["mermaid"]
        data = mermaid_text.encode("utf-8")
        buf = io.BytesIO(data)
        buf.seek(0)
        return StreamingResponse(
            buf,
            media_type="text/plain",
            headers={"Content-Disposition": 'attachment; filename="structure.mmd"'},
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Fehler im /upload/structure/mermaid Endpoint.")
        raise HTTPException(status_code=500, detail="Interner Fehler bei der Mermaid-Erstellung.")
