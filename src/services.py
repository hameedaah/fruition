import json
import logging
import os
from functools import lru_cache

from .classifier import ROOT

DATA = ROOT / "others"
BENEFITS = json.loads((DATA / "Nutritional_Benefits.json").read_text(encoding="utf8"))
GROUPS = json.loads((DATA / "Categorical_Details.json").read_text(encoding="utf8"))
CATEGORIES = {name: group for group in GROUPS.values() for name in group["fruits"]}


def details(name, question=""):
    key = name.lower()
    group = CATEGORIES[key]
    if key in {"taxus_baccata", "ackee", "elderberry"}:
        return group["description"] + " Do not use a photo prediction to decide whether this is safe to eat."
    if "similar" in question.lower():
        return "In the same category: " + ", ".join(
            fruit.replace("_", " ") for fruit in group["fruits"] if fruit != key)
    if any(word in question.lower() for word in ("recipe", "smoothie")):
        return group["smoothie_recipe"].replace("{{fruit}}", key.replace("_", " "))
    return group["description"] + " " + BENEFITS[key]


@lru_cache
def client():
    from google import genai
    return genai.Client(api_key=os.environ["GOOGLE_API_KEY"], http_options={"timeout": 8000})


def answer(name, question):
    if not name:
        return "Identify a fruit first so I know which fruit you mean."
    fallback = details(name, question)
    if not os.getenv("GOOGLE_API_KEY") or not os.getenv("GEMINI_MODEL") or name.lower() in {
        "taxus_baccata", "ackee", "elderberry"
    }:
        return fallback
    try:
        response = client().models.generate_content(
            model=os.environ["GEMINI_MODEL"], contents=question,
            config={"system_instruction": f"Discuss only {name}. Give concise general fruit information. "
                    "Never confirm edibility from a photo or offer medical advice.",
                    "max_output_tokens": 500})
        return response.text or fallback
    except Exception as exc:
        logging.warning("Chat provider unavailable (%s)", type(exc).__name__)
        return fallback
