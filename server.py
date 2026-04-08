import os
import json
import re
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel
from openai import OpenAI

app = FastAPI()

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()

client = None
if OPENROUTER_API_KEY:
    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=OPENROUTER_API_KEY
    )


class ExtractRequest(BaseModel):
    website_text: str
    external_text: str
    website_html: str = ""
    external_html: str = ""


def safe_json_loads(content: str):
    content = content.strip()

    if content.startswith("```"):
        content = content.replace("```json", "").replace("```", "").strip()

    try:
        return json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, re.DOTALL)
        if match:
            return json.loads(match.group(0))
        raise ValueError(f"Model did not return valid JSON.\n\nRaw response:\n{content}")


def normalize_extracted_data(data):
    expected_defaults = {
        "business_name": "",
        "phone": "",
        "email": "",
        "address": "",
        "service_area": "",
        "opening_hours": "",
        "rating": "",
        "business_type": "",
        "description": "",
        "services": [],
        "categories": [],
        "target_customers": [],
        "usp": [],
        "needs_verification": [],
        "missing_fields": [],
        "source_summary": {
            "website_used": True,
            "external_listing_used": True
        }
    }

    for key, default_value in expected_defaults.items():
        if key not in data:
            data[key] = default_value

    list_fields = [
        "services",
        "categories",
        "target_customers",
        "usp",
        "needs_verification",
        "missing_fields"
    ]

    for field in list_fields:
        if not isinstance(data[field], list):
            data[field] = []

    if not isinstance(data["source_summary"], dict):
        data["source_summary"] = {
            "website_used": True,
            "external_listing_used": True
        }

    return data


@app.get("/")
def root():
    return {"message": "Zap backend is running"}


@app.head("/")
def root_head():
    return Response(status_code=200)


@app.get("/health")
def health():
    return {
        "ok": True,
        "openrouter_key_present": bool(OPENROUTER_API_KEY)
    }


@app.head("/health")
def health_head():
    return Response(status_code=200)


@app.post("/extract")
def extract(req: ExtractRequest):
    if client is None:
        raise HTTPException(status_code=500, detail="Missing OPENROUTER_API_KEY on server")

    prompt = f"""
You are an AI onboarding assistant for Zap.

You are given:
1. Text extracted from a client's business website
2. Text extracted from an external business directory listing that represents the client's Dapei Zahav mini-site

Your job is to merge the information into one structured client onboarding record.

Return ONLY valid JSON.
Do not add explanations.
Do not wrap the JSON in markdown.

Return this exact structure:

{{
  "business_name": "",
  "phone": "",
  "email": "",
  "address": "",
  "service_area": "",
  "opening_hours": "",
  "rating": "",
  "business_type": "",
  "description": "",
  "services": [],
  "categories": [],
  "target_customers": [],
  "usp": [],
  "needs_verification": [],
  "missing_fields": [],
  "source_summary": {{
    "website_used": true,
    "external_listing_used": true
  }}
}}

Rules:
- Merge both sources carefully.
- Prefer the most specific and complete value when there is overlap.
- Normalize duplicate services and categories.
- Keep services and categories short and clean.
- "description" should be one short sentence.
- "usp" means selling points such as fast service, emergency service, local coverage, home and small business support.
- "needs_verification" should include details that should be confirmed during onboarding.
- "missing_fields" should include important missing details not found in the sources.
- If a string field is missing, return "".
- If a list field is missing, return [].
- Return JSON only.

BUSINESS WEBSITE TEXT:
{req.website_text[:12000]}

EXTERNAL DIRECTORY TEXT:
{req.external_text[:6000]}
"""

    try:
        response = client.chat.completions.create(
            model="openrouter/free",
            messages=[{"role": "user", "content": prompt}]
        )

        content = response.choices[0].message.content.strip()
        data = safe_json_loads(content)
        return normalize_extracted_data(data)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))