"""Turn a raw email into: text, link features and sender features.
Links are only read as text. They are NEVER opened."""
import email
import html as htmlmod
import re
from email import policy
from email.utils import parseaddr
from urllib.parse import urlparse

# Real brands and their real websites (used for look-alike checks and for data generation).
OFFICIAL = {
    "HDFC Bank": "hdfcbank.com", "State Bank of India": "sbi.co.in", "ICICI Bank": "icicibank.com",
    "Axis Bank": "axisbank.com", "Paytm": "paytm.com", "Amazon": "amazon.in",
    "Microsoft": "microsoft.com", "BlueDart": "bluedart.com", "Netflix": "netflix.com",
    "PayPal": "paypal.com", "Google": "google.com", "Flipkart": "flipkart.com",
}
TOKENS = {d.split(".")[0] for d in OFFICIAL.values()}   # hdfcbank, sbi, paytm, ...
OK_TLDS = {"com", "in", "co.in"}
BAD_TLDS = {"xyz", "top", "click", "info", "online", "site", "icu", "buzz", "link", "club"}
FREE_MAIL = {"gmail.com", "yahoo.com", "outlook.com", "hotmail.com", "rediffmail.com"}
SHORTENERS = {"bit.ly", "tinyurl.com", "t.co", "goo.gl", "is.gd", "cutt.ly"}
KEYWORDS = ("login", "verify", "secure", "update", "account", "confirm", "signin", "kyc", "password", "otp")
SECOND_LEVEL = {"co", "com", "org", "gov", "ac", "net"}

# Real sites of other well-known companies (not brands we imitate in the data, but safe to recognise).
TRUSTED_EXTRA = {"github.com", "linkedin.com", "apple.com", "wikipedia.org", "irctc.co.in", "gov.in", "nic.in"}
# Places where ANYONE can host a page or file: never "trusted", even on a famous domain.
USER_CONTENT = ("docs.google.com", "sites.google.com", "drive.google.com", "forms.gle", "storage.googleapis.com",
                "forms.office.com", "sharepoint.com", "onedrive.live.com", "dropbox.com", "notion.site",
                "weebly.com", "wixsite.com", "blogspot.com", "github.io", "githubusercontent.com")
URL_RE = re.compile(r"https?://[^\s<>\"')]+", re.I)
A_RE = re.compile(r"<a\s[^>]*href=[\"']([^\"']+)[\"'][^>]*>(.*?)</a>", re.I | re.S)
IP_RE = re.compile(r"^\d{1,3}(\.\d{1,3}){3}$")
DOMAIN_IN_TEXT = re.compile(r"([a-z0-9-]+\.)+[a-z]{2,}", re.I)
LEET = str.maketrans("01345", "oleas")

LINK_KEYS = ["n_links", "all_trusted", "url_len", "n_dots", "n_hyphens", "digit_ratio", "has_at", "is_ip", "not_https",
             "n_subdomains", "bad_tld", "brand_fake", "typosquat", "n_keywords", "shortener",
             "punycode", "anchor_mismatch"]
SENDER_KEYS = ["spf_fail", "dkim_fail", "dmarc_fail", "auth_missing", "reply_mismatch",
               "name_brand_mismatch", "from_brand_fake", "from_free", "from_bad_tld", "from_hyphens"]


def reg_domain(host):
    p = host.split(".")
    if len(p) >= 3 and p[-2] in SECOND_LEVEL and len(p[-1]) == 2:
        return ".".join(p[-3:])
    return ".".join(p[-2:])


def _split(reg):
    return reg.split(".", 1) if "." in reg else (reg, "")


def is_official(host):
    base, tld = _split(reg_domain(host))
    return base in TOKENS and tld in OK_TLDS


def _lev(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[-1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def is_user_content(host):
    return any(host == d or host.endswith("." + d) for d in USER_CONTENT)


def is_trusted(host):
    """Real site of a known company, and not a place where anyone can publish a page."""
    if not host or is_user_content(host):
        return False
    return is_official(host) or reg_domain(host) in TRUSTED_EXTRA


def _brand_fake(host):
    # shortcut: plain substring match, so a host like "possibility.com" would trigger "sbi". Fine for a prototype.
    h = host.translate(LEET)          # paypa1-verify.top -> paypal-verify.top
    return (not is_official(host)) and any(t in h for t in TOKENS)


def _typosquat(host):
    base, _ = _split(reg_domain(host))
    if is_official(host):
        return False
    return any(len(t) >= 5 and _lev(base.translate(LEET), t) <= 1 and base != t for t in TOKENS)


def url_feats(url, anchor=""):
    u = urlparse(url if "://" in url else "http://" + url)
    host = (u.hostname or "").lower()
    path = (u.path or "") + ("?" + u.query if u.query else "")
    reg = reg_domain(host)
    tld = _split(reg)[1]
    anchor_dom = DOMAIN_IN_TEXT.search(re.sub(r"<[^>]+>", "", anchor))
    return {
        "trusted": int(is_trusted(host)), "user_content": int(is_user_content(host)),
        "url_len": len(url), "n_dots": host.count("."), "n_hyphens": host.count("-"),
        "digit_ratio": sum(c.isdigit() for c in host) / max(len(host), 1),
        "has_at": int("@" in url.split("//", 1)[-1].split("/", 1)[0]),
        "is_ip": int(bool(IP_RE.match(host))), "not_https": int(u.scheme != "https"),
        "n_subdomains": max(len(host.split(".")) - len(reg.split(".")), 0),
        "bad_tld": int(tld.split(".")[-1] in BAD_TLDS), "brand_fake": int(_brand_fake(host)),
        "typosquat": int(_typosquat(host)), "n_keywords": sum(k in (host + path).lower() for k in KEYWORDS),
        "shortener": int(reg in SHORTENERS), "punycode": int("xn--" in host),
        "anchor_mismatch": int(bool(anchor_dom) and reg_domain(anchor_dom.group(0).lower()) != reg),
        "host": host,
    }


def link_vector(link_feats):
    """One vector per email: number of links + the worst value of each feature."""
    v = {k: 0 for k in LINK_KEYS}
    v["n_links"] = len(link_feats)
    v["all_trusted"] = int(bool(link_feats) and all(f["trusted"] for f in link_feats))   # every link is a known real site
    for f in link_feats:
        for k in LINK_KEYS[2:]:
            v[k] = max(v[k], f[k])
    return [v[k] for k in LINK_KEYS]


def _dom(addr):
    return addr.split("@")[-1].lower().strip(">") if "@" in addr else ""


def sender_feats(msg):
    name, addr = parseaddr(str(msg.get("From", "")))
    dom = _dom(addr)
    rdom = _dom(parseaddr(str(msg.get("Reply-To", "")))[1])
    auth = str(msg.get("Authentication-Results", "")).lower()

    def bad(mech):
        m = re.search(mech + r"=(\w+)", auth)
        return int(bool(m) and m.group(1) in {"fail", "softfail", "none", "permerror", "temperror"})

    nm = name.lower().replace(" ", "")
    claims_brand = any(b.lower().replace(" ", "") in nm for b in OFFICIAL) or any(t in nm for t in TOKENS)
    reg = reg_domain(dom) if dom else ""
    return {
        "spf_fail": bad("spf"), "dkim_fail": bad("dkim"), "dmarc_fail": bad("dmarc"),
        "auth_missing": int(not auth),
        "reply_mismatch": int(bool(rdom) and reg_domain(rdom) != reg),
        "name_brand_mismatch": int(claims_brand and not is_official(dom)),
        "from_brand_fake": int(_brand_fake(dom) or _typosquat(dom)),
        "from_free": int(reg in FREE_MAIL), "from_bad_tld": int(_split(reg)[1].split(".")[-1] in BAD_TLDS),
        "from_hyphens": dom.count("-"), "from_domain": dom, "reply_domain": rdom,
    }


def parse_email(raw):
    """raw: str or bytes (.eml or just pasted text). Returns a dict ready for the models."""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", errors="replace")
    msg = email.message_from_string(raw, policy=policy.default)
    has_headers = bool(msg.get("From"))
    plain, html = [], []
    if has_headers or msg.get("Subject"):
        for part in msg.walk():
            try:
                ctype = part.get_content_type()
                if ctype == "text/plain":
                    plain.append(part.get_content())
                elif ctype == "text/html":
                    html.append(part.get_content())
            except Exception:
                continue
    else:                                    # pasted body only
        plain = [raw]
    html_text = "\n".join(html)
    body = "\n".join(plain) or htmlmod.unescape(re.sub(r"<[^>]+>", " ", html_text))
    links, seen = [], set()
    for href, anchor in A_RE.findall(html_text):
        if href not in seen:
            seen.add(href); links.append((href, anchor))
    for url in URL_RE.findall(body + " " + html_text):
        url = url.rstrip(".,;")
        if url not in seen:
            seen.add(url); links.append((url, ""))
    links = [l for l in links if l[0].lower().startswith(("http", "www"))][:20]
    subject = str(msg.get("Subject", "")) if has_headers or msg.get("Subject") else ""
    return {
        "text": (subject + ". " + re.sub(r"\s+", " ", body))[:5000],
        "links": [url_feats(u, a) | {"url": u} for u, a in links],
        "sender": sender_feats(msg) if has_headers else None,
    }


def vectors(parsed):
    link = link_vector(parsed["links"])
    s = parsed["sender"]
    sender = [s[k] for k in SENDER_KEYS] if s else [0] * len(SENDER_KEYS)
    return link, sender, s is not None
