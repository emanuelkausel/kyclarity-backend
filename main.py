import os
import io
import json
import zipfile
import time
import logging
import subprocess
import tempfile
from typing import Dict, Any, List
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from threading import Lock

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse

import pdfplumber
import pytesseract
from PIL import Image, ImageDraw, ImageFont
from dotenv import load_dotenv
from openai import OpenAI
from pptx import Presentation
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

# .env laden und OpenAI-Client initialisieren
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

app = FastAPI()

# CORS (praktisch für späteres Frontend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # später einschränken
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# OCR-Cache (einfaches In-Memory-Caching)
OCR_CACHE: Dict[str, str] = {}
OCR_CACHE_LOCK = Lock()

# --------------------------------------------------------------------
# Hilfsfunktionen: OCR, LLM, Normalisierung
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
        logger.warning("Konnte Dateigröße nicht bestimmen, verwende Fallback-Key.")
        size = 0
    filename = upload_file.filename or f"file_{id(upload_file)}"
    return f"{filename}|{size}"


def extract_text_with_ocr(upload_file: UploadFile, ocr_lang: str = "deu") -> str:
    """
    Liest ein (ggf. gescanntes) PDF und extrahiert Text per OCR.
    Nutzt pdfplumber, um die Seiten als Bilder zu bekommen, und pytesseract für die Erkennung.
    Nutzt ein einfaches Cache pro Datei.
    """
    file_key = compute_file_key(upload_file)

    # Cache-Hit?
    with OCR_CACHE_LOCK:
        cached = OCR_CACHE.get(file_key)
    if cached is not None:
        logger.info("Nutze OCR-Cache für Datei %s", upload_file.filename)
        return cached

    logger.info("Starte OCR für Datei %s", upload_file.filename)
    all_text: List[str] = []

    try:
        upload_file.file.seek(0)
        with pdfplumber.open(upload_file.file) as pdf:
            for page in pdf.pages:
                try:
                    pil_image = page.to_image(resolution=300).original
                    text = pytesseract.image_to_string(pil_image, lang=ocr_lang)
                    if text:
                        all_text.append(text)
                except Exception:
                    logger.exception("Fehler bei OCR einer Seite in %s", upload_file.filename)
    except Exception:
        logger.exception("Fehler beim Öffnen oder Lesen von %s", upload_file.filename)
        all_text = []

    text_combined = "\n".join(all_text)

    with OCR_CACHE_LOCK:
        OCR_CACHE[file_key] = text_combined

    return text_combined


def extract_entities(text: str) -> Dict[str, Any]:
    """
    Schickt den extrahierten Text an das LLM und holt strukturierte Infos.
    Stellt sicher, dass wirklich reines JSON zurückgeparst werden kann.
    """

    if not text.strip():
        logger.warning("Leerer Text für Entity-Extraktion, gebe leere Struktur zurück.")
        return {
            "companies": [],
            "persons": [],
            "ownerships": [],
        }

    user_prompt = f"""
    Extrahiere strukturierte Daten aus folgendem Text.

    Gib ausschließlich gültiges JSON zurück – ohne Backticks, ohne Markdown
    und ohne zusätzlichen Fließtext.

    Format:
    {{
      "companies": [
        {{
          "name": "...",
          "country": "Österreich" | "Deutschland" | "Liechtenstein" | null,
          "legal_form": "GmbH" | "AG" | "Establishment" | "Ltd." | null
        }}
      ],
      "persons": [
        {{
          "name": "...",
          "role": "Geschäftsführer" | "Alleingesellschafter" | "Notar" | "Director" | ...
        }}
      ],
      "ownerships": [
        {{
          "from": "...",      // Inhaber der Beteiligung (Person oder Gesellschaft)
          "to": "...",        // Zielgesellschaft
          "percentage": 100.0 // Beteiligungsquote als Zahl
        }}
      ]
    }}

    Text:
    {text}
    """

    try:
        response = client.chat.completions.create(
            model="gpt-4.1-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Du bist ein präziser Extraktions-Assistent für "
                        "Unternehmensstrukturen. Antworte ausschließlich mit "
                        "gültigem JSON und ohne Markdown."
                    ),
                },
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
        )
        content = response.choices[0].message.content.strip()
    except Exception as e:
        logger.exception("LLM-Extraktion fehlgeschlagen: %s", e)
        return {
            "companies": [],
            "persons": [],
            "ownerships": [],
            "error": f"LLM extraction failed: {str(e)}",
        }

    # Häufiger Fall: Modell antwortet mit ```json ... ```
    if content.startswith("```"):
        content = content.strip("`").strip()
        if content.lower().startswith("json"):
            content = content[4:].strip()

    try:
        data = json.loads(content)
        if not isinstance(data, dict):
            raise ValueError("LLM response is not a JSON object")
        return data
    except Exception:
        logger.exception("Fehler beim JSON-Parsing der LLM-Antwort.")
        # Fallback: leere Struktur + raw-Antwort
        return {
            "companies": [],
            "persons": [],
            "ownerships": [],
            "raw_response": content,
        }


def normalize_name(name: str) -> str:
    """
    Einfache Normalisierung von Namen (Firmen/Personen), um Dubletten besser zu erkennen.
    """
    return " ".join(name.lower().replace(",", " ").split())


def merge_entities(entities: Dict[str, Any]) -> Dict[str, Any]:
    """
    Führt Unternehmen und Personen mit gleichem (normalisiertem) Namen zusammen.
    Ownerships bleiben inhaltlich gleich, aber Namen werden auf kanonische Schreibweise gemappt.
    """

    companies = entities.get("companies") or []
    persons = entities.get("persons") or []
    ownerships = entities.get("ownerships") or []

    # Firmen mergen
    company_by_norm: Dict[str, Dict[str, Any]] = {}
    for c in companies:
        name = c.get("name")
        if not name:
            continue
        norm = normalize_name(name)
        if norm not in company_by_norm:
            company_by_norm[norm] = {
                "name": name,
                "country": c.get("country"),
                "legal_form": c.get("legal_form"),
            }
        else:
            base = company_by_norm[norm]
            if not base.get("country") and c.get("country"):
                base["country"] = c["country"]
            if not base.get("legal_form") and c.get("legal_form"):
                base["legal_form"] = c["legal_form"]

    merged_companies = list(company_by_norm.values())

    # Personen mergen
    person_by_norm: Dict[str, Dict[str, Any]] = {}
    for p in persons:
        name = p.get("name")
        if not name:
            continue
        norm = normalize_name(name)
        if norm not in person_by_norm:
            person_by_norm[norm] = {
                "name": name,
                "role": p.get("role"),
            }
        else:
            base = person_by_norm[norm]
            if not base.get("role") and p.get("role"):
                base["role"] = p["role"]

    merged_persons = list(person_by_norm.values())

    # Mapping von normalisiertem Namen auf kanonische Schreibweise
    canonical_company_name: Dict[str, str] = {
        normalize_name(c["name"]): c["name"] for c in merged_companies if c.get("name")
    }
    canonical_person_name: Dict[str, str] = {
        normalize_name(p["name"]): p["name"] for p in merged_persons if p.get("name")
    }

    def canonical_name(raw: str) -> str:
        n = normalize_name(raw)
        if n in canonical_company_name:
            return canonical_company_name[n]
        if n in canonical_person_name:
            return canonical_person_name[n]
        return raw

    merged_ownerships: List[Dict[str, Any]] = []
    for o in ownerships:
        frm = o.get("from")
        to = o.get("to")
        if not frm or not to:
            continue
        merged_ownerships.append(
            {
                "from": canonical_name(frm),
                "to": canonical_name(to),
                "percentage": o.get("percentage"),
            }
        )

    return {
        "companies": merged_companies,
        "persons": merged_persons,
        "ownerships": merged_ownerships,
    }

# --------------------------------------------------------------------
# Graphmodell, Konflikte, UBO v2, Mermaid
# --------------------------------------------------------------------


def build_graph(entities: Dict[str, Any]) -> Dict[str, List[Dict[str, Any]]]:
    """
    Baut aus den Entities ein einfaches Graphmodell:
    - nodes: Firmen + Personen
    - edges: Beteiligungsverhältnisse
    """

    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []
    seen_ids = set()

    # Unternehmen als Nodes
    for c in entities.get("companies", []) or []:
        name = c.get("name")
        if not name:
            continue
        norm_name = normalize_name(name)
        node_id = f"company:{norm_name}"
        if node_id in seen_ids:
            continue
        seen_ids.add(node_id)
        nodes.append(
            {
                "id": node_id,
                "label": name,
                "type": "company",
                "country": c.get("country"),
                "legal_form": c.get("legal_form"),
            }
        )

    # Personen als Nodes
    for p in entities.get("persons", []) or []:
        name = p.get("name")
        if not name:
            continue
        norm_name = normalize_name(name)
        node_id = f"person:{norm_name}"
        if node_id in seen_ids:
            continue
        seen_ids.add(node_id)
        nodes.append(
            {
                "id": node_id,
                "label": name,
                "type": "person",
                "role": p.get("role"),
            }
        )

    # Kanten aus Ownerships (from/to bleiben als Namen)
    for o in entities.get("ownerships", []) or []:
        source_name = o.get("from")
        target_name = o.get("to")
        if not source_name or not target_name:
            continue

        edges.append(
            {
                "from": source_name,
                "to": target_name,
                "percentage": o.get("percentage"),
            }
        )

    return {"nodes": nodes, "edges": edges}


def check_company_conflicts(companies: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Sucht nach Widersprüchen in den Stammdaten von Gesellschaften über mehrere Dokumente:
    - unterschiedliche Länder
    - unterschiedliche Rechtsformen
    """

    by_name: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for c in companies or []:
        name = c.get("name")
        if not name:
            continue
        norm_name = normalize_name(name)
        by_name[norm_name].append(c)

    conflicts: List[Dict[str, Any]] = []

    for norm_name, entries in by_name.items():
        countries = {e.get("country") for e in entries if e.get("country")}
        legal_forms = {e.get("legal_form") for e in entries if e.get("legal_form")}

        if len(countries) > 1 or len(legal_forms) > 1:
            conflicts.append(
                {
                    "normalized_name": norm_name,
                    "countries": list(countries),
                    "legal_forms": list(legal_forms),
                    "entries": entries,
                }
            )

    return conflicts


def check_ownership_conflicts(ownerships: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Sucht nach widersprüchlichen Beteiligungsangaben:
    - gleiche (from, to)-Kombination, aber unterschiedliche Prozentwerte
    """

    by_pair: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for o in ownerships or []:
        f = o.get("from")
        t = o.get("to")
        if not f or not t:
            continue
        key = f"{normalize_name(f)}__{normalize_name(t)}"
        by_pair[key].append(o)

    conflicts: List[Dict[str, Any]] = []

    for key, entries in by_pair.items():
        percentages = {e.get("percentage") for e in entries if e.get("percentage") is not None}
        if len(percentages) > 1:
            conflicts.append(
                {
                    "pair_key": key,
                    "percentages": list(percentages),
                    "entries": entries,
                }
            )

    return conflicts


def compute_conflicts(entities: Dict[str, Any]) -> Dict[str, Any]:
    """
    Aggregiert alle Konfliktprüfungen in einem Dict.
    """
    return {
        "companies": check_company_conflicts(entities.get("companies") or []),
        "ownerships": check_ownership_conflicts(entities.get("ownerships") or []),
    }


def compute_ubos(entities: Dict[str, Any], threshold: float = 25.0) -> List[Dict[str, Any]]:
    """
    UBO v2:
    - Ownership-Kanten: from -> to mit Prozent
    - Personen sind Endpunkte, Firmen können Zwischenschichten sein
    - rekursive Propagation der Beteiligung
    - Aggregation je Person und Gesellschaft
    """

    companies = entities.get("companies") or []
    persons = entities.get("persons") or []
    ownerships = entities.get("ownerships") or []

    company_names = {c.get("name") for c in companies if c.get("name")}
    person_names = {p.get("name") for p in persons if p.get("name")}

    holders_by_company: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for o in ownerships:
        frm = o.get("from")
        to = o.get("to")
        pct = o.get("percentage") or 0.0
        if not frm or not to:
            continue
        holders_by_company[to].append({"holder": frm, "percentage": float(pct)})

    results: List[Dict[str, Any]] = []

    for company in companies:
        cname = company.get("name")
        if not cname:
            continue

        ubos_for_company: Dict[str, float] = defaultdict(float)

        def walk(company_name: str, pct_so_far: float, visited: set):
            if company_name in visited:
                return
            visited.add(company_name)

            for item in holders_by_company.get(company_name, []):
                holder = item["holder"]
                pct = item["percentage"] / 100.0
                total_pct = pct_so_far * pct
                if holder in person_names:
                    ubos_for_company[holder] += total_pct * 100.0
                elif holder in company_names:
                    walk(holder, total_pct, visited)
                else:
                    # Unbekannter Typ – ignorieren
                    pass

            visited.remove(company_name)

        walk(cname, 1.0, set())

        ubos_list = [
            {"person": person, "ownership_percentage": round(pct, 4)}
            for person, pct in ubos_for_company.items()
            if pct >= threshold
        ]

        results.append(
            {
                "company": cname,
                "ubos": ubos_list,
                "all_person_holdings": [
                    {"person": person, "ownership_percentage": round(pct, 4)}
                    for person, pct in ubos_for_company.items()
                ],
            }
        )

    return results


def build_mermaid(graph: Dict[str, Any], ubo_analysis: List[Dict[str, Any]]) -> str:
    """
    Erzeugt eine Mermaid-Definition aus dem Graphmodell.
    UBO-Personen werden im Label markiert.
    """

    nodes = graph.get("nodes") or []
    edges = graph.get("edges") or []

    if not nodes:
        return "graph TD\n    %% Keine Knoten gefunden"

    ubo_persons = set()
    for entry in ubo_analysis or []:
        for u in entry.get("ubos", []) or []:
            if u.get("person"):
                ubo_persons.add(u["person"])

    lines: List[str] = ["graph TD"]

    label_to_id: Dict[str, str] = {}

    def make_mermaid_id(raw: str) -> str:
        s = raw.replace(":", "_").replace(" ", "_")
        s = "".join(ch for ch in s if ch.isalnum() or ch in "_")
        if not s:
            s = "n"
        return s

    for node in nodes:
        nid = node["id"]
        label = node["label"]
        mid = make_mermaid_id(nid)
        label_to_id[label] = mid

        node_type = node.get("type") or "node"

        if node_type == "person":
            if label in ubo_persons:
                display = f"{label} (Person, UBO)"
            else:
                display = f"{label} (Person)"
        else:
            display = f"{label} (Gesellschaft)"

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
# Export: PPTX, PNG, PDF, SVG, ZIP
# --------------------------------------------------------------------


def build_pptx(documents, ubo_analysis, mermaid_text: str) -> io.BytesIO:
    prs = Presentation()
    # Titel-Folie
    slide_title = prs.slides.add_slide(prs.slide_layouts[0])
    slide_title.shapes.title.text = "KYC-Strukturreport"
    slide_title.placeholders[1].text = "Automatisch generiert"

    # Dokumentübersicht
    slide_docs = prs.slides.add_slide(prs.slide_layouts[1])
    slide_docs.shapes.title.text = "Dokumente"
    body = slide_docs.placeholders[1].text_frame
    body.text = ""
    for doc in documents:
        p = body.add_paragraph()
        p.text = f"- {doc['filename']}"
        p.level = 0

    # UBO-Slide
    slide_ubos = prs.slides.add_slide(prs.slide_layouts[1])
    slide_ubos.shapes.title.text = "UBO-Analyse"
    body = slide_ubos.placeholders[1].text_frame
    body.text = ""
    for entry in ubo_analysis or []:
        company = entry["company"]
        p = body.add_paragraph()
        p.text = f"Gesellschaft: {company}"
        p.level = 0
        if entry["ubos"]:
            for u in entry["ubos"]:
                q = body.add_paragraph()
                q.text = f"- {u['person']}: {u['ownership_percentage']}%"
                q.level = 1
        else:
            q = body.add_paragraph()
            q.text = "- Keine UBOs ≥ Threshold gefunden"
            q.level = 1

    # Mermaid-Slide (als Text)
    slide_mermaid = prs.slides.add_slide(prs.slide_layouts[1])
    slide_mermaid.shapes.title.text = "Mermaid-Diagramm (Struktur)"
    tf = slide_mermaid.placeholders[1].text_frame
    tf.text = mermaid_text[:4000]  # Sicherheitslimit

    buf = io.BytesIO()
    prs.save(buf)
    buf.seek(0)
    return buf


def build_png(graph, ubo_analysis) -> io.BytesIO:
    """
    Sehr einfache PNG-Text-Exportvariante:
    - listet Firmen, Personen, UBOs und Kanten textuell auf.
    """
    width, height = 1200, 800
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default()

    lines: List[str] = []
    lines.append("KYC-Struktur (Textübersicht)")
    lines.append("")
    lines.append("Gesellschaften:")
    for n in graph.get("nodes", []):
        if n.get("type") == "company":
            lines.append(f"- {n['label']} ({n.get('legal_form')}, {n.get('country')})")
    lines.append("")
    lines.append("Personen:")
    for n in graph.get("nodes", []):
        if n.get("type") == "person":
            lines.append(f"- {n['label']} ({n.get('role')})")
    lines.append("")
    lines.append("Beteiligungen:")
    for e in graph.get("edges", []):
        lines.append(f"- {e['from']} -> {e['to']} ({e.get('percentage')}%)")
    lines.append("")
    lines.append("UBOs:")
    for entry in ubo_analysis or []:
        lines.append(f"Gesellschaft: {entry['company']}")
        if entry["ubos"]:
            for u in entry["ubos"]:
                lines.append(f"  - {u['person']}: {u['ownership_percentage']}%")
        else:
            lines.append("  - Keine UBOs ≥ Threshold gefunden")
    text = "\n".join(lines)

    draw.multiline_text((20, 20), text, font=font, fill="black", spacing=4)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    buf.seek(0)
    return buf


def build_pdf(documents, graph, ubo_analysis) -> io.BytesIO:
    """
    Einfache PDF-Ausgabe mit Textübersicht (Report).
    """
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    width, height = A4

    y = height - 40
    c.setFont("Helvetica-Bold", 14)
    c.drawString(40, y, "KYC-Strukturreport")
    y -= 30

    c.setFont("Helvetica", 10)
    c.drawString(40, y, "Dokumente:")
    y -= 15
    for doc in documents:
        c.drawString(60, y, f"- {doc['filename']}")
        y -= 12

    y -= 10
    c.drawString(40, y, "Gesellschaften:")
    y -= 15
    for n in graph.get("nodes", []):
        if n.get("type") == "company":
            c.drawString(60, y, f"- {n['label']} ({n.get('legal_form')}, {n.get('country')})")
            y -= 12

    y -= 10
    c.drawString(40, y, "Personen:")
    y -= 15
    for n in graph.get("nodes", []):
        if n.get("type") == "person":
            c.drawString(60, y, f"- {n['label']} ({n.get('role')})")
            y -= 12

    y -= 10
    c.drawString(40, y, "Beteiligungen:")
    y -= 15
    for e in graph.get("edges", []):
        c.drawString(60, y, f"- {e['from']} -> {e['to']} ({e.get('percentage')}%)")
        y -= 12

    y -= 10
    c.drawString(40, y, "UBO-Analyse:")
    y -= 15
    for entry in ubo_analysis or []:
        c.drawString(60, y, f"Gesellschaft: {entry['company']}")
        y -= 12
        if entry["ubos"]:
            for u in entry["ubos"]:
                c.drawString(80, y, f"- {u['person']}: {u['ownership_percentage']}%")
                y -= 12
        else:
            c.drawString(80, y, "- Keine UBOs ≥ Threshold gefunden")
            y -= 12

    c.showPage()
    c.save()
    buf.seek(0)
    return buf


def build_mermaid_svg(mermaid_text: str) -> io.BytesIO:
    """
    Wandelt eine Mermaid-Definition via mermaid-cli (mmdc) in SVG um.
    Voraussetzung: mermaid-cli ist auf dem System installiert (mmdc im PATH).

    Installation (z.B.):
      npm install -g @mermaid-js/mermaid-cli
    """
    with tempfile.TemporaryDirectory() as tmpdir:
        mmd_path = os.path.join(tmpdir, "graph.mmd")
        svg_path = os.path.join(tmpdir, "graph.svg")

        # Mermaid-Text in temporäre .mmd-Datei schreiben
        with open(mmd_path, "w", encoding="utf-8") as f:
            f.write(mermaid_text)

        # mmdc aufrufen
        try:
            subprocess.run(
                ["mmdc", "-i", mmd_path, "-o", svg_path],
                check=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
        except subprocess.CalledProcessError as e:
            stderr = e.stderr.decode("utf-8", errors="ignore")
            logger.error("Mermaid-cli Fehler: %s", stderr)
            raise RuntimeError("Mermaid-zu-SVG-Konvertierung fehlgeschlagen")

        # SVG einlesen
        with open(svg_path, "rb") as f:
            data = f.read()

    buf = io.BytesIO(data)
    buf.seek(0)
    return buf


def build_zip_package(result: Dict[str, Any]) -> io.BytesIO:
    """
    Erstellt ein ZIP mit:
    - kyc_report.pdf
    - kyc_report.pptx
    - kyc_structure.png
    - analysis.json
    - structure.mmd (Mermaid)
    """

    documents = result["documents"]
    graph = result["graph"]
    ubo_analysis = result["ubo_analysis"]
    mermaid_text = result["mermaid"]

    pdf_buf = build_pdf(documents, graph, ubo_analysis)
    pptx_buf = build_pptx(documents, ubo_analysis, mermaid_text)
    png_buf = build_png(graph, ubo_analysis)

    analysis_json = json.dumps(
        {
            "documents": documents,
            "entities": result["entities"],
            "graph": graph,
            "ubo_analysis": ubo_analysis,
            "conflicts": result["conflicts"],
        },
        indent=2,
        ensure_ascii=False,
    )

    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("kyc_report.pdf", pdf_buf.getvalue())
        z.writestr("kyc_report.pptx", pptx_buf.getvalue())
        z.writestr("kyc_structure.png", png_buf.getvalue())
        z.writestr("analysis.json", analysis_json.encode("utf-8"))
        z.writestr("structure.mmd", mermaid_text.encode("utf-8"))

    zip_buf.seek(0)
    return zip_buf

# --------------------------------------------------------------------
# zentrale Verarbeitung + API-Endpunkte
# --------------------------------------------------------------------


def process_documents(
    files: List[UploadFile],
    threshold: float = 25.0,
    ocr_lang: str = "deu",
) -> Dict[str, Any]:
    """
    Zentraler Verarbeitungsschritt:
    - OCR pro Datei (parallel, mit Caching)
    - combined_text für LLM
    - raw_entities, merged_entities
    - graph, conflicts, ubo_analysis, mermaid
    """
    start_time = time.perf_counter()
    logger.info(
        "Starte Verarbeitung von %d Dokument(en) mit threshold=%.2f, ocr_lang=%s",
        len(files),
        threshold,
        ocr_lang,
    )

    all_texts: List[str] = []
    doc_infos: List[Dict[str, Any]] = []

    # Parallele OCR
    def ocr_task(f: UploadFile) -> str:
        return extract_text_with_ocr(f, ocr_lang)

    try:
        with ThreadPoolExecutor(max_workers=min(4, max(1, len(files)))) as executor:
            futures = [executor.submit(ocr_task, f) for f in files]
            for idx, (f, fut) in enumerate(zip(files, futures)):
                try:
                    text = fut.result()
                except Exception:
                    logger.exception("Fehler bei OCR für Datei %s", f.filename)
                    text = ""
                all_texts.append(f"### DOCUMENT {idx+1}: {f.filename}\n{text}\n")
                doc_infos.append(
                    {
                        "filename": f.filename,
                        "preview_text": text[:500],
                    }
                )
    except Exception:
        logger.exception("Fehler bei der parallelen OCR-Verarbeitung.")
        raise

    combined_text = "\n\n".join(all_texts)

    raw_entities = extract_entities(combined_text)
    if not isinstance(raw_entities, dict):
        raw_entities = {"raw_response": raw_entities}

    merged_entities = merge_entities(raw_entities)
    graph = build_graph(merged_entities)
    conflicts = compute_conflicts(merged_entities)
    ubo_analysis = compute_ubos(merged_entities, threshold=threshold)
    mermaid_diagram = build_mermaid(graph, ubo_analysis)

    duration = time.perf_counter() - start_time
    logger.info(
        "Verarbeitung abgeschlossen: %d Dokument(e) in %.2f Sekunden.",
        len(files),
        duration,
    )

    return {
        "documents": doc_infos,
        "raw_entities": raw_entities,
        "entities": merged_entities,
        "graph": graph,
        "conflicts": conflicts,
        "ubo_analysis": ubo_analysis,
        "mermaid": mermaid_diagram,
        "meta": {
            "processing_seconds": round(duration, 3),
            "document_count": len(files),
            "threshold": threshold,
            "ocr_lang": ocr_lang,
        },
    }


@app.get("/")
def root():
    return {"status": "running"}


@app.post("/upload")
async def upload_documents(
    files: List[UploadFile] = File(...),
    threshold: float = 25.0,
    ocr_lang: str = "deu",
):
    """
    JSON-API:
    - ein oder mehrere Dokumente hochladen (mehrere PDFs einfach ins Feld ziehen)
    - komplette Analyse zurückgeben
    - konfigurierbare Parameter: threshold (UBO-Schwelle), ocr_lang (z. B. "deu", "deu+eng")
    """
    if not files:
        raise HTTPException(status_code=400, detail="Keine Dateien übergeben.")
    try:
        result = process_documents(files, threshold=threshold, ocr_lang=ocr_lang)
        return result
    except HTTPException:
        raise
    except Exception:
        logger.exception("Fehler im /upload Endpoint.")
        raise HTTPException(status_code=500, detail="Interner Fehler bei der Dokumentverarbeitung.")


@app.post("/upload/all-exports")
async def upload_and_get_all_exports(
    files: List[UploadFile] = File(...),
    threshold: float = 25.0,
    ocr_lang: str = "deu",
):
    """
    Einmal Dokumente hochladen, alle Exporte erhalten:
    - ZIP mit PDF, PPTX, PNG, analysis.json, structure.mmd
    - konfigurierbare Parameter: threshold (UBO-Schwelle), ocr_lang
    """
    if not files:
        raise HTTPException(status_code=400, detail="Keine Dateien übergeben.")
    try:
        result = process_documents(files, threshold=threshold, ocr_lang=ocr_lang)
        zip_buf = build_zip_package(result)
        return StreamingResponse(
            zip_buf,
            media_type="application/zip",
            headers={"Content-Disposition": 'attachment; filename="kyc_exports.zip"'},
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Fehler im /upload/all-exports Endpoint.")
        raise HTTPException(status_code=500, detail="Interner Fehler bei der Export-Erstellung.")


@app.post("/upload/graph")
async def upload_and_get_graph(
    files: List[UploadFile] = File(...),
    threshold: float = 25.0,
    ocr_lang: str = "deu",
):
    """
    Spezieller Endpoint nur für Struktur/Graph:
    - gibt Dokumente, Graph, UBO-Analyse, Mermaid und Konflikte zurück
    - konfigurierbare Parameter: threshold (UBO-Schwelle), ocr_lang
    """
    if not files:
        raise HTTPException(status_code=400, detail="Keine Dateien übergeben.")
    try:
        result = process_documents(files, threshold=threshold, ocr_lang=ocr_lang)
        return {
            "documents": result["documents"],
            "graph": result["graph"],
            "ubo_analysis": result["ubo_analysis"],
            "mermaid": result["mermaid"],
            "conflicts": result["conflicts"],
            "meta": result["meta"],
        }
    except HTTPException:
        raise
    except Exception:
        logger.exception("Fehler im /upload/graph Endpoint.")
        raise HTTPException(status_code=500, detail="Interner Fehler bei der Graph-Erstellung.")


@app.post("/upload/graph/png")
async def upload_and_get_graph_png(
    files: List[UploadFile] = File(...),
    threshold: float = 25.0,
    ocr_lang: str = "deu",
):
    """
    Liefert die Struktur als PNG-Bild:
    - nutzt den bestehenden Graph + UBO-Analyse
    - ideal, um im Browser/Frontend direkt ein Bild anzuzeigen
    """
    if not files:
        raise HTTPException(status_code=400, detail="Keine Dateien übergeben.")

    try:
        result = process_documents(files, threshold=threshold, ocr_lang=ocr_lang)
        png_buf = build_png(result["graph"], result["ubo_analysis"])
        return StreamingResponse(
            png_buf,
            media_type="image/png",
            headers={"Content-Disposition": 'inline; filename="kyc_graph.png"'},
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Fehler im /upload/graph/png Endpoint.")
        raise HTTPException(status_code=500, detail="Interner Fehler bei der PNG-Erstellung.")


@app.post("/upload/graph/svg")
async def upload_and_get_graph_svg(
    files: List[UploadFile] = File(...),
    threshold: float = 25.0,
    ocr_lang: str = "deu",
):
    """
    Liefert die Struktur als SVG, gerendert aus der Mermaid-Definition.
    Voraussetzung: mermaid-cli (mmdc) ist installiert.
    """
    if not files:
        raise HTTPException(status_code=400, detail="Keine Dateien übergeben.")

    try:
        result = process_documents(files, threshold=threshold, ocr_lang=ocr_lang)
        mermaid_text = result["mermaid"]

        try:
            svg_buf = build_mermaid_svg(mermaid_text)
        except RuntimeError as e:
            logger.exception("Mermaid-SVG-Erstellung fehlgeschlagen.")
            raise HTTPException(status_code=500, detail=str(e))

        return StreamingResponse(
            svg_buf,
            media_type="image/svg+xml",
            headers={"Content-Disposition": 'inline; filename="kyc_graph.svg"'},
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Fehler im /upload/graph/svg Endpoint.")
        raise HTTPException(status_code=500, detail="Interner Fehler bei der SVG-Erstellung.")


@app.post("/upload/report/pdf")
async def upload_and_get_pdf_report(
    files: List[UploadFile] = File(...),
    threshold: float = 25.0,
    ocr_lang: str = "deu",
):
    """
    Liefert nur den PDF-Report (ohne ZIP).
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


@app.post("/upload/report/pptx")
async def upload_and_get_pptx_report(
    files: List[UploadFile] = File(...),
    threshold: float = 25.0,
    ocr_lang: str = "deu",
):
    """
    Liefert nur den PPTX-Report (ohne ZIP).
    """
    if not files:
        raise HTTPException(status_code=400, detail="Keine Dateien übergeben.")
    try:
        result = process_documents(files, threshold=threshold, ocr_lang=ocr_lang)
        pptx_buf = build_pptx(result["documents"], result["ubo_analysis"], result["mermaid"])
        return StreamingResponse(
            pptx_buf,
            media_type="application/vnd.openxmlformats-officedocument.presentationml.presentation",
            headers={"Content-Disposition": 'attachment; filename="kyc_report.pptx"'},
        )
    except HTTPException:
        raise
    except Exception:
        logger.exception("Fehler im /upload/report/pptx Endpoint.")
        raise HTTPException(status_code=500, detail="Interner Fehler bei der PPTX-Erstellung.")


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
        raise HTTPException(status_code=500, detail="Interner Fehler bei der JSON-Erstellung.")


@app.post("/upload/structure/mermaid")
async def upload_and_get_mermaid_file(
    files: List[UploadFile] = File(...),
    threshold: float = 25.0,
    ocr_lang: str = "deu",
):
    """
    Liefert nur die Mermaid-Definition als .mmd-Datei (structure.mmd).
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
