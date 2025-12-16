import os
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI

app = FastAPI()

# OpenAI Client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# CORS zulassen (Frontend → Backend)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# FINALER GPT-PROMPT
FINAL_PROMPT = """
You will receive one or multiple uploaded documents in arbitrary formats 
(PDF, Word, PowerPoint, images/scans, diagrams). These documents may be in 
any major Western language (e.g., English, German, French, Spanish, Italian, 
Portuguese, Dutch). Your task is to automatically detect the language, read 
and understand the content, and extract all relevant corporate-structure 
information.

Extract the following elements comprehensively:

1. Entities:
   - Legal entities (companies, partnerships, foundations)
   - Natural persons
   - Trusts and contractual structures
   - Include: name, type, jurisdiction (if identifiable), roles, identifiers 
     (e.g., registration numbers), and additional relevant attributes.

2. Relationships:
   - Shareholding relationships with percentages
   - Control relationships (voting rights, control contracts, trust structures)
   - Management relationships (director, Geschäftsführer, CEO, board members)
   - Indirect ownership and nested structures

3. UBO (Ultimate Beneficial Owner) information:
   - Identify UBOs where possible
   - Calculate indirect ownership paths
   - Mark any uncertainties

4. Ambiguities:
   - Note unclear, contradictory, or incomplete information

Output Format:
Return ONLY and EXCLUSIVELY the following JSON structure:

{
  "entities": [...],
  "relationships": [...],
  "ubo_analysis": {...},
  "ambiguities": [...]
}

Rules:
- Always comply with the exact JSON format above.
- No explanations outside JSON.
- Consolidate information across all uploaded files.
- Apply identical logic regardless of the source language.
"""


@app.post("/extract")
async def extract(files: list[UploadFile] = File(...)):
    """Empfängt hochgeladene Files und leitet sie an GPT zur Extraktion weiter."""
    file_inputs = []

    # Dateien in GPT-kompatibles Format überführen
    for f in files:
        file_inputs.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_file",
                        "input_file": {
                            "mime_type": f.content_type,
                            "data": await f.read(),
                        },
                    }
                ],
            }
        )

    # Anfrage an GPT senden
    response = client.chat.completions.create(
        model="gpt-4.1",  # falls verfügbar: "gpt-5.1"
        messages=[
            {"role": "system", "content": FINAL_PROMPT},
            *file_inputs,
        ],
    )

    # JSON-Antwort extrahieren
    result = response.choices[0].message.content
    return {"json": result}
