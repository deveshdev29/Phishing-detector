"""Makes a synthetic email dataset (raw .eml text) because the sandbox has no internet.
Two 'sources' (A and B) use DIFFERENT wording, so training on A and testing on B shows
how the model behaves on new attacks. Phishing comes in two styles: 'classic' (typos, shouting)
and 'ai' (fluent, polite, personal - what ChatGPT-like tools write). All data is fake; no real links."""
import csv
import random
from email.message import EmailMessage

from features import OFFICIAL

NAMES = ["Aarav", "Priya", "Rahul", "Sneha", "Vikram", "Ananya", "Rohan", "Meera", "Karan", "Isha", "Devesh", "Neha"]
CITIES = ["Mumbai", "Delhi", "Pune", "Chennai", "Kolkata", "Lucknow", "Noida", "Jaipur"]
AGENTS = ["Rakesh", "Sunita", "Amit", "Pooja", "Nikhil"]
WORDS = ["secure", "login", "verify", "update", "kyc", "support", "alert", "account"]
TLDS = ["xyz", "top", "info", "click", "online", "net", "com", "site"]

# ---------- phishing wording: PHISH[source][style] ----------
PHISH = {
    "A": {
        "classic": dict(
            subj=["URGENT: {brand} account suspended", "Your {brand} KYC expire today", "Payment faild - action required"],
            open=["Dear Customer,", "Dear valued user,", "ATTENTION {brand} USER!", "Dear Sir/Madam,"],
            body=["Your {brand} account has been temporarly suspended due to unusual activity.",
                  "We noticed a unauthorised login attempt on you account.",
                  "Your KYC is expire today and your account will be blocked.",
                  "Payment of Rs {amount} is faild. Update your detail now."],
            act=["Click here to verify your account immediatly:", "Kindly login to confirm you password and OTP:",
                 "Update now to avoid permanent block:"],
            close=["Thanks, {brand} Security Team", "Regards, Customer Care", "{brand} Team"]),
        "ai": dict(
            subj=["Action needed: new sign-in to your {brand} account", "Your {brand} payment could not be processed",
                  "Please confirm your details to keep your {brand} services active"],
            open=["Hi {name},", "Hello {name},", "Dear {name},"],
            body=["I hope you're doing well. I'm writing from the {brand} security desk because we noticed a sign-in "
                  "to your account from a new device in {city} earlier today.",
                  "As part of our routine annual compliance review, we need you to re-confirm your contact details "
                  "so your {brand} services continue without interruption.",
                  "We were unable to process your recent payment of Rs {amount}. To avoid a service interruption, "
                  "please review your payment method within {hours} hours."],
            act=["You can review and confirm the activity securely using the link below:",
                 "It only takes a minute to complete the verification here:", "Please sign in below to resolve this:"],
            close=["Thank you for your prompt attention to this matter. Warm regards, {brand} Customer Security",
                   "We appreciate your cooperation. Best, {agent} | {brand} Support"]),
    },
    "B": {
        "classic": dict(
            subj=["Congratulation! You won", "Parcel held at customs", "Mailbox storage full", "Password expire in {hours} hours"],
            open=["Hello,", "Dear Account Holder,", "Hi user,", "Greetings from {brand}"],
            body=["Congratulations! You have been selected to receive a cashback of Rs {amount} from {brand}.",
                  "Your parcel is held at customs, pay a small fee of Rs {amount} to get delivery.",
                  "Your mailbox storage is full and incoming mails will be rejected.",
                  "Your password will expire in {hours} hours, keep same password by clicking below."],
            act=["Claim now:", "Proceed here to pay fee:", "Increase storage here:", "Keep password:"],
            close=["Do not ignore this message.", "{brand} Admin", "Thank you."]),
        "ai": dict(
            subj=["Quick heads-up on your {brand} subscription", "Invoice approval needed", "Document waiting for you, {name}",
                  "Shared file: Salary_Revision"],
            open=["Hi {name}, hope your week is going smoothly.", "Hello {name}, thanks for your patience.",
                  "Good morning {name},"],
            body=["Quick heads-up: your {brand} subscription couldn't renew because the card on file was declined.",
                  "Following up on the invoice for Rs {amount} shared earlier this week. Could you approve it before end of day?",
                  "A payroll document is pending your review in the HR portal. Access closes in {hours} hours.",
                  "A shared file named Salary_Revision is waiting for you, and it needs your sign-in to open."],
            act=["Here's the quickest way to sort it out:", "You can open it with your work credentials here:",
                 "Happy to help if anything looks off. Start here:"],
            close=["Many thanks for your help. Kind regards, {agent}", "Appreciate it, {agent} ({brand} Billing)"]),
    },
}
NOLINK_ACT = ["Reply to this email with your account number and OTP.", "Reply with your password so we can restore access."]

# ---------- legitimate wording: LEGIT[source] = list of (subject, body); {link} marks a link ----------
LEGIT = {
    "A": [
        ("Your order #{n} is confirmed", "Hi {name}, thank you for your order. It will arrive by Friday. Track your package: {link}"),
        ("Your {brand} monthly statement", "Dear {name}, your statement is ready. Log in to the official app or website to view it: {link}\nWe will never ask for your password or OTP."),
        ("Reminder: team meeting tomorrow", "Hi {name}, reminder about the team meeting tomorrow at 10. Urgent: please send your updates by 5 PM today. Agenda: {link}"),
        ("This week's top stories", "Hello {name}, here are this week's top stories, picked for you. Read more: {link}\nUnsubscribe anytime."),
        ("Your OTP", "Your OTP is {n}. Do not share it with anyone. {brand} will never call to ask for it."),
        ("Semester exam timetable", "Dear students, the semester exam timetable is out. Please check the college portal: {link} and verify your subject codes."),
        ("New sign-in noticed", "Hi {name}, we noticed a new sign-in to your account from {city}. If this was you, no action is needed. If not, open the app to secure your account: {link}"),
    ],
    "B": [
        ("Invoice #{n} from your vendor", "Hi {name}, please find the invoice for Rs {amount} attached. Payment is due next month. Details: {link}"),
        ("Calendar invite: project review", "{name} invited you to a project review on Monday. Join the call: {link}. Let me know if the time does not work."),
        ("Your package has shipped", "Good news {name}! Your {brand} package shipped today from {city}. Estimated delivery in 3 days. Track it here: {link}"),
        ("Reset your password", "Hi {name}, you asked to reset your password. Use this link within {hours} hours; if you did not ask, ignore this email: {link}"),
        ("Receipt for your subscription", "Thanks {name}, your {brand} subscription renewed for Rs {amount}. Manage it in your account settings: {link}"),
        ("Holiday schedule", "Dear team, the office will be closed next Friday. Please complete pending tasks and confirm your leave. Thanks, {agent}"),
        ("lunch?", "hey {name}, are you free for lunch tomorrow? Also check this article, it was good: {link}"),
    ],
}
EXTERNAL = ["https://zoom.us/j/{n}", "https://meet.google.com/abc-defg-hij", "https://www.linkedin.com/in/{name}-{n}",
            "https://forms.office.com/r/{n}", "https://acme-startup.xyz/blog/post-{n}", "https://bit.ly/3xYz{n}",
            "https://medium.com/@{name}/story-{n}", "https://github.com/{name}/project-{n}", "https://www.apple.com/support/{n}",
            "https://docs.google.com/document/d/{n}/edit", "https://forms.office.com/r/{n}"]


def lookalike(official_dom, rng):
    base = official_dom.split(".")[0]
    kind = rng.choice(["hyphen", "typo", "digit", "subdomain", "ip", "hyphen"])
    tld = rng.choice(TLDS)
    if kind == "hyphen":
        return f"{base}-{rng.choice(WORDS)}.{tld}"
    if kind == "typo":
        i = rng.randrange(1, len(base) - 1)
        return f"{base[:i]}{base[i + 1:]}.{tld}" if rng.random() < .5 else f"{base[:i]}{base[i]}{base[i:]}.{tld}"
    if kind == "digit":
        return base.replace("l", "1").replace("o", "0").replace("i", "1", 1) + f".{tld}"
    if kind == "subdomain":
        return f"{official_dom}.{rng.choice(WORDS)}-{rng.choice(WORDS)}.{tld}"
    return ".".join(str(rng.randint(11, 250)) for _ in range(4))


def fake_url(brand_dom, rng):
    host = lookalike(brand_dom, rng)
    scheme = "http" if rng.random() < .45 else "https"
    path = rng.choice(["/login", "/verify?id={n}", "/secure/update", "/kyc/confirm?session={n}", "/signin"])
    return f"{scheme}://{host}{path}".replace("{n}", str(rng.randint(10000, 99999)))


def real_url(brand_dom, rng, tracking):
    n = rng.randint(100000, 999999)
    if tracking:
        return f"https://click.{brand_dom}/track?id={n}{n}&utm_source=email&utm_campaign={rng.choice(WORDS)}"
    path = rng.choice(["/account/statement", "/orders/track", "/help/contact-us", "/offers/today", "/login",
                       "/your-orders", "/support/faq", f"/products/{n}", "/security/alerts", "/verify-email"])
    host = rng.choice(["www.", "", "m.", "help."]) + brand_dom        # real sites are also used without www
    return f"https://{host}{path}" + (f"?ref={n}" if rng.random() < .6 else "")


def _fill(s, v):
    return s.format(**v)


def _auth(rng, p_pass, rate_missing=0.1):
    if rng.random() < rate_missing:
        return None
    def one():
        return "pass" if rng.random() < p_pass else rng.choice(["fail", "softfail", "none"])
    return f"mx.example.com; spf={one()} smtp.mailfrom=x; dkim={one()}; dmarc={one()}"


def make_email(label, style, source, rng):
    brand, bdom = rng.choice(list(OFFICIAL.items()))
    v = dict(brand=brand, name=rng.choice(NAMES), city=rng.choice(CITIES), amount=rng.randint(500, 49999),
             hours=rng.choice([2, 6, 12, 24, 48]), agent=rng.choice(AGENTS), n=rng.randint(100000, 999999))
    msg = EmailMessage()
    anchor, href = None, None
    if label == 1:
        P = PHISH[source][style]
        subject = _fill(rng.choice(P["subj"]), v)
        stealth = rng.random() < .25      # hijacked real account + clean link: only the wording is a tell
        nolink = rng.random() < (.3 if stealth else .06)
        if nolink:
            act, link = rng.choice(NOLINK_ACT), ""
        else:
            act = rng.choice(P["act"])
            clean = ["https://bit.ly/3kPq9Z", "https://docs.google.com/forms/d/e/1FAIpQLSd{n}/viewform".format(**v),
                     "https://forms.office.com/r/{n}".format(**v), "https://sites.google.com/view/hr-portal{n}".format(**v),
                     "https://zoom.us/j/{n}".format(**v)]
            link = fake_url(bdom, rng) if (rng.random() < .88 and not stealth) else rng.choice(clean)
        text = f"{_fill(rng.choice(P['open']), v)}\n\n{_fill(rng.choice(P['body']), v)}\n\n{act}\n{link}\n\n{_fill(rng.choice(P['close']), v)}"
        href = link or None
        # sender
        kind = "compromised" if stealth else rng.choices(["lookalike", "free", "random", "compromised"], [.5, .15, .2, .15])[0]
        if kind == "lookalike":
            addr = f"{rng.choice(['security', 'alerts', 'support', 'noreply', 'care'])}@{lookalike(bdom, rng)}"
        elif kind == "free":
            addr = f"{brand.lower().replace(' ', '')}.support{rng.randint(1, 99)}@gmail.com"
        elif kind == "random":
            addr = f"info@mailer-{rng.choice(WORDS)}.{rng.choice(TLDS)}"
        else:
            addr = f"hr@{rng.choice(['sunrisetextiles', 'greenfieldschool', 'patelsons'])}.in"
        name = v["agent"] if stealth else (brand if rng.random() < .85 else v["agent"])
        auth = _auth(rng, .96 if stealth else {"lookalike": .45, "free": .85, "random": .35, "compromised": .9}[kind])
        reply = None if stealth else (f"help{rng.randint(1, 999)}@gmail.com" if rng.random() < .4 else None)
        if href and not stealth and rng.random() < .35:                      # HTML link that SHOWS the real brand site
            anchor = f"www.{bdom}" if rng.random() < .6 else "Verify Now"
    else:
        subj_t, body_t = rng.choice(LEGIT[source])
        subject = _fill(subj_t, v)
        link = ""
        if "{link}" in body_t:
            r = rng.random()
            if r < .45:
                link = real_url(bdom, rng, tracking=False)
            elif r < .7:
                link = real_url(bdom, rng, tracking=True)
            else:
                link = _fill(rng.choice(EXTERNAL), v).replace("{n}", str(rng.randint(10000, 99999)))
        text = _fill(body_t.replace("{link}", link), v)
        href = link or None
        r = rng.random()
        if r < .6:
            addr, name = f"noreply@{bdom}", brand
        elif r < .85:
            addr, name = f"{v['agent'].lower()}@{rng.choice(['acmecorp.in', 'iitcollege.ac.in', 'northwind.com'])}", v["agent"]
        else:
            addr, name = f"{v['agent'].lower()}{rng.randint(1, 99)}@gmail.com", v["agent"]
        auth = _auth(rng, .96)
        reply = None
        if href and rng.random() < .35:
            anchor = rng.choice(["View details", "Track package", href.split("/")[2]])

    msg["From"] = f"{name} <{addr}>"
    msg["To"] = f"{v['name'].lower()}@example.org"
    msg["Subject"] = subject
    if reply:
        msg["Reply-To"] = reply
    if auth:
        msg["Authentication-Results"] = auth
    msg.set_content(text)
    if href and anchor is not None:
        html = "<html><body>" + "".join(f"<p>{l}</p>" for l in text.split("\n") if href not in l) + \
               f'<p><a href="{href}">{anchor}</a></p></body></html>'
        msg.add_alternative(html, subtype="html")
    return msg.as_string()


def build(n_per_class, source, seed):
    rng = random.Random(seed)
    rows = []
    for i in range(n_per_class):
        rows.append((make_email(0, "legit", source, rng), 0, source, "legit"))
        style = "classic" if i % 2 == 0 else "ai"
        rows.append((make_email(1, style, source, rng), 1, source, style))
    return rows


def save(rows, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["raw", "label", "source", "style"])
        w.writerows(rows)


def load(path):
    with open(path, newline="", encoding="utf-8") as f:
        return [(r["raw"], int(r["label"]), r["source"], r["style"]) for r in csv.DictReader(f)]


if __name__ == "__main__":
    import os
    os.makedirs("data", exist_ok=True)
    save(build(2500, "A", 1), "data/source_A.csv")   # 5000 emails: train / val / test
    save(build(750, "B", 2), "data/source_B.csv")    # 1500 emails: unseen wording, test only
    save(build(400, "B", 3), "data/source_B_val.csv")  # 800 emails: same new wording style, used ONLY to tune fusion + threshold
    print("saved data/source_A.csv (5000) and data/source_B.csv (1500)")
