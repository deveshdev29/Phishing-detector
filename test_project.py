"""Small self-check.  Run:  python test_project.py   (needs models/model.joblib from train.py)"""
import os, tempfile
os.environ["FEEDBACK_DB"] = os.path.join(tempfile.mkdtemp(), "fb.db")
import features, predict, app as webapp

PHISH = """From: PayPal <security@paypa1-verify.top>
Reply-To: help9@gmail.com
Subject: URGENT: payment failed
Authentication-Results: mx.example.com; spf=fail smtp.mailfrom=x; dkim=none; dmarc=fail

Dear customer, your PayPal account is suspended. Verify immediately to avoid a block:
http://paypa1-verify.top/login?id=1
"""
SAFE = """From: Amazon <noreply@amazon.in>
Subject: Your order has shipped
Authentication-Results: mx.example.com; spf=pass smtp.mailfrom=x; dkim=pass; dmarc=pass

Hi Rahul, your package shipped today. Track it: https://www.amazon.in/orders/track?ref=1
"""

# feature checks
p = features.parse_email(PHISH)
assert p["links"][0]["brand_fake"] == 1 and p["links"][0]["not_https"] == 1
assert p["sender"]["spf_fail"] == 1 and p["sender"]["reply_mismatch"] == 1
assert features.parse_email(SAFE)["links"][0]["brand_fake"] == 0
assert features.parse_email("just some pasted text https://x.com")["sender"] is None
h = features.parse_email('From: a@b.com\nSubject: hi\nContent-Type: text/html\n\n<a href="http://evil.top/x">www.amazon.in</a>')
assert h["links"][0]["anchor_mismatch"] == 1

# model checks
a, b = predict.analyze(PHISH), predict.analyze(SAFE)
assert a["label"] == "Phishing" and b["label"] == "Safe", (a["label"], b["label"])
assert a["reasons"] and a["ms"] < 2000

# regression: the two samples on the web page, and genuine emails from many senders must NOT be flagged
import re
page = open("static/index.html").read()
s1 = re.search(r"s1:`(.*?)`,", page, re.S).group(1); s2 = re.search(r"s2:`(.*?)`\}", page, re.S).group(1)
assert predict.analyze(s1)["label"] == "Phishing"
assert predict.analyze(s2)["label"] == "Safe", predict.analyze(s2)
AUTH = "Authentication-Results: mx.example.com; spf=pass; dkim=pass; dmarc=pass\n"
for frm, link in [("Flipkart <offers@flipkart.com>", "https://www.flipkart.com/offers/big-sale?src=mail"),
                  ("HDFC Bank <alerts@hdfcbank.com>", "https://www.hdfcbank.com/netbanking"),
                  ("GitHub <noreply@github.com>", "https://github.com/password_reset/abc123"),
                  ("Paytm <no-reply@paytm.com>", "https://paytm.com/receipt/884211"),
                  ("Amazon <noreply@amazon.in>", "https://amazon.in/your-orders")]:
    r = predict.analyze(f"From: {frm}\nSubject: Hello\n{AUTH}\nHi Rahul, here is your update. Details: {link}")
    assert r["label"] == "Safe", (frm, r["label"], r["score"])

# URL checker
u = predict.analyze_url
assert u("https://www.amazon.in/orders/track?ref=1")["label"] == "Safe" and u("amazon.in")["label"] == "Safe"
for bad in ["http://hdfcbank-secure.xyz/verify/login", "http://203.0.113.9/login", "https://paypa1-verify.top/signin",
            "https://hdfcbank.com.verify-login.xyz/kyc"]:
    assert u(bad)["label"] == "Phishing", bad
assert u("https://example.com")["label"] == "Suspicious"          # unknown site: never called Phishing without a red flag
for junk in ["", "ftp://x.com/a", "not a url", "localhost", "a b.com", "http://" + "a" * 3000 + ".com"]:
    try:
        u(junk); raise SystemExit(f"should have been rejected: {junk[:20]!r}")
    except ValueError:
        pass

# API checks
c = webapp.app.test_client()
r = c.post("/api/analyze", json={"email": PHISH}); assert r.status_code == 200 and r.json["label"] == "Phishing"
r = c.post("/api/analyze", data={"file": (__import__("io").BytesIO(SAFE.encode()), "a.eml")}); assert r.json["label"] == "Safe"
assert c.post("/api/analyze", json={}).status_code == 400
assert c.post("/api/analyze", json={"email": "   "}).status_code == 400
assert c.post("/api/feedback", json={"id": a["id"], "predicted": "Phishing", "correct": "Phishing"}).status_code == 200
assert c.post("/api/feedback", json={"id": "x", "predicted": "bad", "correct": "Safe"}).status_code == 400
assert c.get("/").status_code == 200
r = c.post("/api/check_url", json={"url": "http://paypa1-verify.top/signin"}); assert r.status_code == 200 and r.json["label"] == "Phishing"
assert c.post("/api/check_url", json={"url": "nope nope"}).status_code == 400
assert c.post("/api/check_url", json={"url": 5}).status_code == 400
assert c.post("/api/check_url", json={}).status_code == 400
print("all checks passed")
