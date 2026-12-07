"""Web app + API.  Run:  python app.py   then open http://127.0.0.1:5000
Emails are analysed in memory and NOT stored. Feedback stores only a short hash + the labels."""
import os
import sqlite3
import time

from flask import Flask, jsonify, request, send_from_directory

import predict

DB = os.environ.get("FEEDBACK_DB", "feedback.db")
LABELS = {"Safe", "Suspicious", "Phishing"}
app = Flask(__name__, static_folder="static")
app.config["MAX_CONTENT_LENGTH"] = 1_000_000          # reject anything over 1 MB


def db():
    con = sqlite3.connect(DB)
    con.execute("CREATE TABLE IF NOT EXISTS feedback (email_id TEXT, predicted TEXT, correct TEXT, ts REAL)")
    return con


@app.get("/")
def home():
    return send_from_directory("static", "index.html")


@app.post("/api/analyze")
def analyze():
    """JSON {"email": "<text>"}  or  multipart form with a file field named 'file' (.eml)."""
    if "file" in request.files:
        raw = request.files["file"].read()
    else:
        raw = (request.get_json(silent=True) or {}).get("email")
    if isinstance(raw, str):
        raw = raw.encode("utf-8")
    if not raw or not raw.strip():
        return jsonify(error="Send an email as JSON {'email': '...'} or upload a file."), 400
    return jsonify(predict.analyze(raw.decode("utf-8", errors="replace")))


@app.post("/api/check_url")
def check_url():
    """JSON {"url": "https://..."}  ->  label, score, reasons. The address is never opened."""
    url = (request.get_json(silent=True) or {}).get("url")
    if not isinstance(url, str):
        return jsonify(error="Send JSON like {'url': 'https://example.com'}."), 400
    try:
        return jsonify(predict.analyze_url(url))
    except ValueError as e:
        return jsonify(error=str(e)), 400


@app.post("/api/feedback")
def feedback():
    d = request.get_json(silent=True) or {}
    if d.get("correct") not in LABELS or d.get("predicted") not in LABELS or not str(d.get("id", "")).isalnum():
        return jsonify(error="Need id, predicted and correct (Safe/Suspicious/Phishing)."), 400
    with db() as con:
        con.execute("INSERT INTO feedback VALUES (?,?,?,?)", (d["id"][:16], d["predicted"], d["correct"], time.time()))
    return jsonify(ok=True)


@app.get("/api/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    predict.load()
    app.run(host="127.0.0.1", port=5000)
