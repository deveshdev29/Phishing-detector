# AI-Based Phishing Email Detector

Checks an email using **three signals** and explains the result in simple words:

| Signal | What it looks at | Model |
|---|---|---|
| Text | the words and tone (urgency, pressure, odd requests) | TF-IDF + Logistic Regression |
| Links | look-alike domains, IP links, `@`, http, shorteners, text-vs-real-link mismatch | Random Forest |
| Sender | SPF/DKIM/DMARC results, Reply-To mismatch, fake brand name, free-mail | Random Forest |

A small **fusion** model (Logistic Regression) learns how much to trust each signal and gives one risk score:
**Safe** (< 0.25), **Suspicious** (from 0.25), **Phishing** (from the threshold chosen in training so that at most 2% of genuine validation emails are flagged; currently 0.61).
The "why" comes from the words that pushed the text score up and the warning flags found in links and sender.

There is also a **single web address checker** (box on the page, or `/api/check_url`). Links are only read as text. **They are never opened.** Everything runs on your own computer.

## Run it
```
pip install -r requirements.txt
python train.py          # makes data, trains, prints results, saves models/model.joblib  (~1 min)
python test_project.py   # self-check
python app.py            # open http://127.0.0.1:5000
```

## API
```
curl -X POST localhost:5000/api/analyze -H "Content-Type: application/json" -d '{"email": "From: ...\n\nBody..."}'
curl -X POST localhost:5000/api/analyze -F file=@mail.eml
curl -X POST localhost:5000/api/check_url -H "Content-Type: application/json" -d '{"url": "http://hdfcbank-secure.xyz/login"}'
curl -X POST localhost:5000/api/feedback -H "Content-Type: application/json" -d '{"id":"<id from result>","predicted":"Safe","correct":"Phishing"}'
```

## Files
- `features.py`  reads an email, builds link and sender features
- `data.py`      makes the synthetic dataset (two "sources" with different wording)
- `train.py`     trains, compares with baselines, saves results to `results/`
- `predict.py`   scores one email and writes the explanation
- `app.py`, `static/index.html`  web page + API
- `test_project.py`  self-check

## Important honesty note
The sandbox this was built in had no internet, so the public datasets in the proposal (Nazario, PhishTank, Tranco...)
were **not** used. The data is synthetic (template based, no real links). Results show that the pipeline works and how
the signals compare; they do **not** prove accuracy on real-world email. To use real data, replace the two CSV files
(`raw,label,source,style` columns, raw = full .eml text) and run `train.py` again.
Other differences from the proposal: scikit-learn models instead of DistilBERT/XGBoost, Flask instead of FastAPI,
and simple explanations instead of SHAP.
