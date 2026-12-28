import json
import logging
import os
import re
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
    if re.search(r"\b(stor(?:e|age|ing)|keep|refrigerat\w*|fridge|preserve|last|fresh|shelf life)\b", question.lower()):
        if key == "grape":
            return "Keep grapes dry in the refrigerator. Rinse them under running water just before eating."
        if key == "apple":
            return "Keep apples in the refrigerator crisper drawer. Separate any bruised apples."
        return f"I don't have local storage guidance for {key.replace('_', ' ')}."
    if "similar" in question.lower():
        return "In the same category: " + ", ".join(
            fruit.replace("_", " ") for fruit in group["fruits"] if fruit != key)
    if any(word in question.lower() for word in ("recipe", "smoothie")):
        return group["smoothie_recipe"].replace("{{fruit}}", key.replace("_", " "))
    if question and not re.search(r"\b(nutri\w*|benefits?|vitamins?|tell me about|description|what is this)\b", question.lower()):
        return "I can't answer that from the local fruit guide. Try asking about similar fruits or a smoothie recipe."
    return group["description"] + " " + BENEFITS[key]


def setting(key):
    return os.getenv(key, "").strip().strip("'\"").strip()


@lru_cache
def client():
    from google import genai
    return genai.Client(api_key=setting("GOOGLE_API_KEY"), http_options={"timeout": 8000})


def answer(name, question):
    if not name:
        return {"response": "Identify a fruit first so I know which fruit you mean.", "source": "local"}
    fallback = {"response": details(name, question), "source": "local"}
    if not setting("GOOGLE_API_KEY") or not setting("GEMINI_MODEL") or name.lower() in {
        "taxus_baccata", "ackee", "elderberry"
    }:
        return fallback
    try:
        response = client().models.generate_content(
            model=setting("GEMINI_MODEL").removeprefix("models/"), contents=question,
            config={"system_instruction": f"Discuss only {name}. Give concise general fruit information. "
                    "Never confirm edibility from a photo or offer medical advice.",
                    "max_output_tokens": 500})
        text = (response.text or "").strip()
        if text:
            return {"response": text, "source": "gemini"}
        logging.warning("Gemini returned no text")
    except Exception as exc:
        # Avoid logging provider messages, keys or user questions.
        payload = getattr(exc, "details", None)
        error = payload.get("error", payload) if isinstance(payload, dict) else None
        items = error.get("details") if isinstance(error, dict) else None
        reason = next((d["reason"] for d in (items if isinstance(items, list) else [])
                       if isinstance(d, dict) and isinstance(d.get("reason"), str)
                       and re.fullmatch("[A-Z_]{1,64}", d["reason"])), "UNKNOWN")
        status = getattr(exc, "status", None)
        if not isinstance(status, str) or not re.fullmatch("[A-Z_]{1,64}", status):
            status = "-"
        if reason == "UNKNOWN":
            # Some 400 responses contain only a message. Log a fixed category.
            message = str(getattr(exc, "message", "")).lower()
            for phrase, category in (
                ("api key not valid", "API_KEY_INVALID"),
                ("api key expired", "API_KEY_EXPIRED"),
                ("user location", "LOCATION_RESTRICTION"),
                ("free tier", "FREE_TIER_RESTRICTION"),
                ("billing", "BILLING"),
                ("invalid json payload", "INVALID_PAYLOAD"),
            ):
                if phrase in message:
                    reason = category
                    break
        code = getattr(exc, "code", None)
        logging.warning("Gemini request failed: %s HTTP=%s reason=%s status=%s",
                        type(exc).__name__, code if isinstance(code, int) else "-", reason, status)
    return fallback
