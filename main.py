import os
from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from openai import OpenAI

app = FastAPI()

# OpenAI client
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Allow all origins (your frontend is external)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Final GPT prompt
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
    """
    Accepts uploaded files, forwards their (text) contents to GPT,
    and returns structured JSON.
    """
    file_inputs = []

    # Convert uploaded files into GPT input format
    for f in files:
        raw_data = await f.read()
        # Minimalinvasiv: Bytes in lesbaren Text umwandeln,
        # damit der Request JSON-serialisierbar ist.
        text_content = raw_data.decode("utf-8", errors="ignore")

        file_inputs.append(
            {
                "role": "user",
                "content": (
                    f"Filename: {f.filename}\n"
                    f"MIME type: {f.content_type}\n\n"
                    f"Content:\n{text_content}"
                ),
            }
        )

    # Send to GPT (verwende ein existierendes Modell)
    response = client.chat.completions.create(
        model="gpt-5.1",
        messages=[
            {"role": "system", "content": FINAL_PROMPT},
            *file_inputs,
        ],
    )

    output = response.choices[0].message.content
    return {"json": output}
