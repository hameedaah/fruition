import json
import logging
import os
import re
import urllib.error
import urllib.request
from http.client import HTTPException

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


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def generate(name, question, model, key):
    instruction = (f"Discuss only {name}. Give concise general fruit information. "
                   "Never confirm edibility from a photo or offer medical advice.")
    body = {
        "contents": [{"role": "user", "parts": [{"text": question}]}],
        "systemInstruction": {"parts": [{"text": instruction}]},
        "generationConfig": {"maxOutputTokens": 500},
    }
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    request = urllib.request.Request(url, json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "x-goog-api-key": key})
    with urllib.request.build_opener(NoRedirect).open(request, timeout=25) as response:
        payload = json.load(response)
    candidates = payload.get("candidates") or []
    if not candidates or candidates[0].get("finishReason") not in (None, "STOP", "MAX_TOKENS"):
        return ""
    parts = candidates[0].get("content", {}).get("parts", [])
    return "".join(part.get("text", "") for part in parts if not part.get("thought")).strip()


def log_failure(exc):
    # Only log structured identifiers, never provider messages or credentials.
    try:
        with exc:
            error = json.load(exc).get("error", {})
        if not isinstance(error, dict):
            error = {}
    except (ValueError, AttributeError, OSError, HTTPException):
        error = {}
    items = error.get("details") if isinstance(error, dict) else None
    reason = next((d["reason"] for d in (items if isinstance(items, list) else [])
                   if isinstance(d, dict) and isinstance(d.get("reason"), str)
                   and re.fullmatch("[A-Z_]{1,64}", d["reason"])), "UNKNOWN")
    status = error.get("status")
    if not isinstance(status, str) or not re.fullmatch("[A-Z_]{1,64}", status):
        status = "-"
    if reason == "UNKNOWN":
        # Some 400 responses contain only a message. Log a fixed category.
        message = str(error.get("message", "")).lower()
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
    logging.warning("Gemini REST request failed: HTTP=%s reason=%s status=%s",
                    exc.code, reason, status)


def answer(name, question):
    if not name:
        return {"response": "Identify a fruit first so I know which fruit you mean.", "source": "local"}
    fallback = {"response": details(name, question), "source": "local"}
    key = setting("GOOGLE_API_KEY")
    model = setting("GEMINI_MODEL").removeprefix("models/")
    if not key or not model or name.lower() in {"taxus_baccata", "ackee", "elderberry"}:
        return fallback
    if not re.fullmatch(r"[a-zA-Z0-9_.-]+", model):
        logging.warning("Invalid GEMINI_MODEL format")
        return fallback
    try:
        text = generate(name, question, model, key)
        if text:
            return {"response": text, "source": "gemini"}
        logging.warning("Gemini REST returned no usable text")
    except urllib.error.HTTPError as exc:
        log_failure(exc)
    except (OSError, HTTPException, ValueError, AttributeError, TypeError, KeyError) as exc:
        logging.warning("Gemini REST unavailable: %s", type(exc).__name__)
    return fallback
