"""Load the trained models, score an email, and explain the result in simple words."""
import hashlib
import re
import time
from pathlib import Path

import joblib
import numpy as np

from urllib.parse import urlparse

from features import SENDER_KEYS, LINK_KEYS, parse_email, vectors, link_vector, url_feats

MODEL_PATH = Path(__file__).parent / "models" / "model.joblib"
_bundle = None
URGENT_RE = re.compile(r"\b(urgent|immediately|immediatly|within \d+ hours?|today|expires?|expire|suspended|"
                       r"blocked|final warning|act now|end of day)\b", re.I)

LINK_REASONS = {
    "brand_fake": "uses a famous brand name but is not that brand's real website",
    "typosquat": "is a misspelled copy of a real brand's website name",
    "is_ip": "uses a raw IP address instead of a website name",
    "has_at": "contains an '@' sign, a trick to hide the real address",
    "not_https": "does not use a secure (https) connection",
    "bad_tld": "ends in a domain type often used for throw-away sites",
    "shortener": "is a shortened link that hides where it really goes",
    "anchor_mismatch": "the text you see shows one website but the link really goes to another",
    "punycode": "uses look-alike international characters",
}
SENDER_REASONS = {
    "spf_fail": "SPF check failed: the sending server is not approved for this domain",
    "dkim_fail": "DKIM check failed: the message signature is missing or not valid",
    "dmarc_fail": "DMARC check failed: the domain's own policy rejects this message",
    "reply_mismatch": "the Reply-To address ({rd}) is different from the sender, so replies go elsewhere",
    "name_brand_mismatch": "the sender name claims to be a known brand, but the address is from {fd}",
    "from_brand_fake": "the sender domain ({fd}) imitates a real brand",
    "from_free": "a free mail address ({fd}) is used for an official-looking message",
    "from_bad_tld": "the sender domain ({fd}) ends in a throw-away domain type",
}


def load():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


def signals(b, texts, L, S, has_headers):
    """Three scores per email: text, link, sender (0 = safe, 1 = phishing)."""
    t = b["text"].predict_proba(texts)[:, 1]
    l = b["link"].predict_proba(np.array(L))[:, 1]
    s = b["sender"].predict_proba(np.array(S))[:, 1]
    s = np.where(np.array(has_headers), s, 0.5)       # no headers pasted -> sender signal is neutral
    return np.c_[t, l, s]


def label_for(b, score):
    return "Phishing" if score >= b["thr_phish"] else "Suspicious" if score >= b["thr_susp"] else "Safe"


def _text_reasons(b, text, t_score):
    out = []
    if t_score < 0.5:
        return out
    tf, clf = b["text"].named_steps["tfidf"], b["text"].named_steps["clf"]
    x = tf.transform([text])
    contrib = x.multiply(clf.coef_[0]).tocoo()
    names = tf.get_feature_names_out()
    top = sorted(zip(contrib.data, contrib.col), reverse=True)[:4]
    words = [names[c] for v, c in top if v > 0]
    if words:
        out.append("The wording looks like phishing (key words: " + ", ".join(f'"{w}"' for w in words) + ")")
    urgent = sorted({m.lower() for m in URGENT_RE.findall(text)})
    if urgent:
        out.append("The message pushes you to act fast (" + ", ".join(urgent[:3]) + ")")
    return out


def analyze(raw):
    t0 = time.perf_counter()
    b = load()
    p = parse_email(raw)
    L, S, has_headers = vectors(p)
    sig = signals(b, [p["text"]], [L], [S], [has_headers])
    score = float(b["fusion"].predict_proba(sig)[0, 1])
    label = label_for(b, score)

    # score each link on its own so we can show which one is the dangerous one
    links = []
    for lf in p["links"]:
        ls = float(b["link"].predict_proba(np.array([link_vector([lf])]))[0, 1])
        flags = [k for k in LINK_REASONS if lf[k]] + (["has several login/verify words"] if lf["n_keywords"] >= 2 else [])
        links.append({"url": lf["url"], "host": lf["host"], "score": round(ls, 3), "flags": flags})
    links.sort(key=lambda x: -x["score"])

    reasons = _text_reasons(b, p["text"], float(sig[0, 0]))
    if links and links[0]["score"] >= 0.5:
        top = p["links"][[l["url"] for l in p["links"]].index(links[0]["url"])]
        for k in LINK_REASONS:
            if top[k]:
                reasons.append(f'The link to {top["host"]} {LINK_REASONS[k]}')
        if top["n_keywords"] >= 2:
            reasons.append(f'The link to {top["host"]} has several login/verify words in it')
    s = p["sender"]
    notes = []
    if s:
        for k, msg in SENDER_REASONS.items():
            if s[k]:
                reasons.append("Sender: " + msg.format(fd=s["from_domain"], rd=s["reply_domain"]))
        if s["auth_missing"]:
            notes.append("The email has no authentication results (SPF/DKIM/DMARC), so these checks were skipped.")
    else:
        notes.append("No email headers were found (only text was pasted), so sender checks were skipped. Paste the full email or upload the .eml file for a better result.")
    if links and links[0]["score"] >= 0.5 and not any(r.startswith("The link") for r in reasons):
        reasons.append(f'The link to {links[0]["host"]} is rated risky because of its overall shape (length, structure, words in it)')
    if not reasons:
        reasons = ["No strong warning signs found in the wording, the links or the sender."] if label == "Safe" else \
                  ["The combined score is raised, but no single clear warning sign stood out. Treat it with care."]
    advice = {"Phishing": "Do not click any link or reply. Report it to your IT team and delete it.",
              "Suspicious": "Be careful. Do not click links; open the official website by typing its address yourself.",
              "Safe": "No strong warning signs, but stay careful with any request for passwords or OTPs."}[label]
    return {
        "id": hashlib.sha256(raw if isinstance(raw, bytes) else raw.encode()).hexdigest()[:12],
        "label": label, "score": round(score, 3), "advice": advice,
        "signals": {"text": round(float(sig[0, 0]), 3), "link": round(float(sig[0, 1]), 3),
                    "sender": round(float(sig[0, 2]), 3) if s else None},
        "reasons": reasons, "links": links[:5], "notes": notes,
        "ms": round((time.perf_counter() - t0) * 1000, 1),
    }


def analyze_url(url):
    """Check ONE web address. Only the text of the address is examined; it is never opened or looked up."""
    url = (url or "").strip()
    if not url or len(url) > 2048 or re.search(r"\s", url):
        raise ValueError("Enter one web address (no spaces, up to 2048 characters).")
    if not re.match(r"^[a-z][a-z0-9+.-]*://", url, re.I):
        url = "https://" + url                      # typed without a scheme: assume https
    if urlparse(url).scheme.lower() not in ("http", "https"):
        raise ValueError("Only http and https web addresses can be checked.")
    f = url_feats(url)
    if not f["host"] or "." not in f["host"]:
        raise ValueError("That does not look like a web address.")
    b = load()
    score = float(b["link"].predict_proba(np.array([link_vector([f])]))[0, 1])
    label = "Phishing" if score >= b["thr_url_phish"] else "Suspicious" if score >= b["thr_url_susp"] else "Safe"
    strong = sum(f[k] for k in ("brand_fake", "typosquat", "is_ip", "has_at", "punycode"))
    weak = sum([f["bad_tld"], f["not_https"], f["n_keywords"] >= 2, f["n_subdomains"] >= 3])
    if label == "Phishing" and strong == 0 and weak < 2:
        label = "Suspicious"      # an address alone cannot be PROVEN bad without a concrete red flag
    reasons = [f"This address {LINK_REASONS[k]}" for k in LINK_REASONS if f[k]]
    if f["n_keywords"] >= 2:
        reasons.append("This address has several login/verify words in it")
    if f["n_subdomains"] >= 3:
        reasons.append("This address has many sub-parts before the main domain, which can hide the real site")
    if f["user_content"]:
        reasons.append("This is a public page/file hosting service: anyone can publish a page here, so check who shared it with you")
    if f["trusted"] and not reasons:
        reasons.append(f"{f['host']} belongs to a well-known company")
    if not reasons:
        reasons = ["No warning signs found in the structure of this address."] if label == "Safe" else \
                  ["No clear red flag, but this is not a well-known site, so it cannot be vouched for from the address alone."]
    advice = {"Phishing": "Do not open this link or enter any password or OTP on it.",
              "Suspicious": "Be careful. Type the company's website address yourself instead of using this link.",
              "Safe": "No strong warning signs in the address itself."}[label]
    return {"url": url, "host": f["host"], "label": label, "score": round(score, 3), "advice": advice, "reasons": reasons,
            "notes": ["Only the address text was checked. The page was not opened and no reputation list was used."]}
