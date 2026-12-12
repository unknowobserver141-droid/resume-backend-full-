# Flask backend for the Resume & Job Matching Platform.
# Colab: !pip install flask flask-cors pyngrok requests
import os, re, json, logging, requests
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)
logging.basicConfig(level=logging.INFO)

GEMINI_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "")  # leave empty to auto-pick a current Flash model for your key
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta"
_picked = {"name": ""}

# Set these from your Colab notebook after loading your model:  app.clf = clf ; app.vectorizer = vectorizer
clf = None
vectorizer = None

def model_score(text: str) -> int:
    """Returns the RandomForest resume score. Adapt the predict line if your model outputs something other than 0-100."""
    if clf is None:
        raise RuntimeError("model not loaded")
    X = vectorizer.transform([text]) if vectorizer is not None else [text]
    return int(clf.predict(X)[0])

def has_skill(text, skill):
    return re.search(r"(?<![a-z0-9])" + re.escape(skill) + r"(?![a-z0-9])", text) is not None

def pick_model():
    """Ask Google which models this key can use, and choose the newest stable Flash model."""
    r = requests.get(f"{GEMINI_URL}/models", headers={"x-goog-api-key": GEMINI_KEY}, params={"pageSize": 200}, timeout=15)
    r.raise_for_status()
    names = [m["name"].split("/", 1)[1] for m in r.json().get("models", [])
             if "generateContent" in m.get("supportedGenerationMethods", [])]
    bad = ("image", "tts", "live", "audio", "embedding", "robotics", "computer", "lite")
    flash = sorted((n for n in names if "flash" in n and not any(b in n for b in bad)), reverse=True)
    stable = [n for n in flash if "preview" not in n and "exp" not in n]
    choice = (stable or flash or names or [""])[0]
    app.logger.info("Gemini model picked: %s (available: %s)", choice, names[:12])
    return choice

def gemini_feedback(resume_text, job_title, description, matched, missing):
    if not GEMINI_KEY:
        return []
    prompt = (f"You are a recruiter. Job: {job_title}. {description}\n"
              f"Matched skills: {matched}. Missing skills: {missing}.\n"
              "Give 4 short, specific resume-improvement tips as a JSON array of strings, nothing else.\n\n"
              f"Resume:\n{resume_text[:6000]}")
    body = {"contents": [{"parts": [{"text": prompt}]}], "generationConfig": {"responseMimeType": "application/json"}}
    try:
        for attempt in (1, 2):
            model = GEMINI_MODEL or _picked["name"] or pick_model()
            _picked["name"] = model
            r = requests.post(f"{GEMINI_URL}/models/{model}:generateContent",
                              headers={"x-goog-api-key": GEMINI_KEY, "Content-Type": "application/json"}, json=body, timeout=25)
            if r.status_code == 404 and attempt == 1:      # model name retired: re-pick once
                app.logger.warning("Model %s not found, picking another", model)
                _picked["name"] = pick_model()
                if _picked["name"] == model:
                    break
                continue
            r.raise_for_status()
            tips = json.loads(r.json()["candidates"][0]["content"]["parts"][0]["text"])
            return [str(t) for t in tips][:6]
    except Exception as e:
        app.logger.warning("Gemini failed: %s", e)
    return []

@app.route("/health")
def health():
    return jsonify({"ok": True, "server_version": "v3-platform", "ml_ready": clf is not None, "gemini": bool(GEMINI_KEY)})

@app.route("/analyze", methods=["POST"])
def analyze():
    d = request.get_json(force=True)
    app.logger.info("PAYLOAD KEYS: %s", list(d.keys()))
    text = d.get("resume_text", "")
    raw = d.get("required_skills", "")
    required = [s.strip().lower() for s in (raw if isinstance(raw, list) else raw.split(",")) if s.strip()]
    if not required:
        app.logger.warning("required_skills is EMPTY, job_match will be 0")
    low = text.lower()
    matched = [s for s in required if has_skill(low, s)]
    missing = [s for s in required if s not in matched]
    job_match = round(len(matched) / len(required) * 100) if required else 0
    try:
        resume_score = int(model_score(text))
    except Exception as e:
        app.logger.warning("ML model unavailable: %s", e)
        resume_score = None
    app.logger.info("JOB=%r REQUIRED=%s matched=%s job_match=%s resume_score=%s",
                    d.get("job_title"), required, matched, job_match, resume_score)
    return jsonify({
        "server_version": "v3-platform",
        "resume_score": resume_score, "job_match": job_match,
        "matched": matched, "missing": missing,
        "matched_count": len(matched), "total_required": len(required),
        "feedback": gemini_feedback(text, d.get("job_title", ""), d.get("job_description", ""), matched, missing),
    })

if __name__ == "__main__":
    # Colab: from pyngrok import ngrok; print(ngrok.connect(5000)); then run this app on port 5000
    app.run(port=5000)
