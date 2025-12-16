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
    """Accepts uploaded files, forwards them to GPT, and returns structured JSON."""
    file_inputs = []

    # Convert uploaded files into GPT input format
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

    # Send to GPT (use "gpt-5.1" when available)
    response = client.chat.completions.create(
        model="gpt-4.1",
        messages=[
            {"role": "system", "content": FINAL_PROMPT},
            *file_inputs,
        ],
    )

    output = response.choices[0].message.content
    return {"json": output}
