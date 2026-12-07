"""Train everything and write models/model.joblib + results/metrics.json (+ chart).
Run:  python train.py"""
import json
import os
import re
import time

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

import data
from features import parse_email, vectors
import predict

SEED = 42
os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)
if not os.path.exists("data/source_B_val.csv"):
    os.makedirs("data", exist_ok=True)
    data.save(data.build(2500, "A", 1), "data/source_A.csv")
    data.save(data.build(750, "B", 2), "data/source_B.csv")
    data.save(data.build(400, "B", 3), "data/source_B_val.csv")


def featurize(rows):
    texts, L, S, H = [], [], [], []
    for raw, *_ in rows:
        p = parse_email(raw)
        l, s, h = vectors(p)
        texts.append(p["text"]); L.append(l); S.append(s); H.append(h)
    return dict(text=texts, L=np.array(L), S=np.array(S), H=np.array(H),
                y=np.array([r[1] for r in rows]), style=np.array([r[3] for r in rows]))


def take(d, idx):
    return {k: (v[idx] if isinstance(v, np.ndarray) else [v[i] for i in idx]) for k, v in d.items()}


A, B = featurize(data.load("data/source_A.csv")), featurize(data.load("data/source_B.csv"))
BV = featurize(data.load("data/source_B_val.csv"))

# 70 / 15 / 15 split of source A (stratified by label + style); source B is only for testing
strat = [f"{y}{s}" for y, s in zip(A["y"], A["style"])]
idx = np.arange(len(A["y"]))
i_tr, i_rest = train_test_split(idx, test_size=0.30, random_state=SEED, stratify=strat)
i_va, i_te = train_test_split(i_rest, test_size=0.50, random_state=SEED, stratify=[strat[i] for i in i_rest])
TR, VA, TE_A = take(A, i_tr), take(A, i_va), take(A, i_te)

# ---- three base models ----
text_model = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
                       ("clf", LogisticRegression(C=3, max_iter=1000))]).fit(TR["text"], TR["y"])
link_model = RandomForestClassifier(200, min_samples_leaf=3, random_state=SEED, n_jobs=-1).fit(TR["L"], TR["y"])
sender_model = RandomForestClassifier(200, min_samples_leaf=3, random_state=SEED, n_jobs=-1).fit(TR["S"], TR["y"])
bundle = dict(text=text_model, link=link_model, sender=sender_model)

# ---- fusion: learns how much to trust each signal ----
# v1 (rejected): tuned on same-source validation. The text model looks perfect there, so fusion over-trusts it.
# v2 (shipped): tuned on a validation set from a DIFFERENT source (BV), so it sees realistic text errors.
def fit_fusion(D):
    sig = predict.signals(bundle, D["text"], D["L"], D["S"], D["H"])
    aug = sig.copy(); aug[:, 2] = 0.5                  # copies with "no headers" so pasted text still works
    model = LogisticRegression(C=10, max_iter=1000).fit(np.vstack([sig, aug]), np.concatenate([D["y"], D["y"]]))
    p = model.predict_proba(sig)[:, 1]
    legit = p[D["y"] == 0]                             # Phishing when validation false-positive rate <= 2%
    thr = next((t for t in np.arange(0.5, 1.0, 0.01) if (legit >= t).mean() <= 0.02), 0.99)
    return model, float(round(thr, 2))

fusion_v1, thr_v1 = fit_fusion(VA)
bundle["fusion"], bundle["thr_phish"] = fit_fusion(BV)
bundle["thr_susp"] = 0.25
# URL-only checker: same idea, using the link model alone (false-positive rate <= 2% on the new-source validation set)
_lk = bundle["link"].predict_proba(BV["L"])[:, 1][BV["y"] == 0]
bundle["thr_url_phish"] = float(round(next((x for x in np.arange(0.5, 1.0, 0.01) if (_lk >= x).mean() <= 0.02), 0.99), 2))
bundle["thr_url_susp"] = 0.25
joblib.dump(bundle, predict.MODEL_PATH)

# ---- baselines ----
KEYWORDS = re.compile(r"\b(urgent|verify|suspended|blocked|password|otp|kyc|click here|account)\b", re.I)
rule_pred = lambda D: np.array([int(bool(KEYWORDS.search(t))) for t in D["text"]])
tfidf_lr = Pipeline([("tfidf", TfidfVectorizer(min_df=2)), ("clf", LogisticRegression(max_iter=1000))]).fit(TR["text"], TR["y"])
struct = lambda D: np.c_[D["L"], D["S"]]
rf_struct = RandomForestClassifier(200, min_samples_leaf=3, random_state=SEED, n_jobs=-1).fit(struct(TR), TR["y"])


def metrics(y, pred, prob=None):
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return dict(precision=precision_score(y, pred), recall=recall_score(y, pred), f1=f1_score(y, pred),
                fpr=fp / (fp + tn), auc=roc_auc_score(y, prob) if prob is not None else None, fp=int(fp), fn=int(fn))


def evaluate(D):
    sig = predict.signals(bundle, D["text"], D["L"], D["S"], D["H"])
    fused = bundle["fusion"].predict_proba(sig)[:, 1]
    out = {
        "1. Keyword rule filter": metrics(D["y"], rule_pred(D)),
        "2. TF-IDF + Logistic Regression (text only)": metrics(D["y"], tfidf_lr.predict(D["text"]),
                                                                tfidf_lr.predict_proba(D["text"])[:, 1]),
        "3. Random Forest on links + sender (no text)": metrics(D["y"], rf_struct.predict(struct(D)),
                                                                 rf_struct.predict_proba(struct(D))[:, 1]),
        "4. Our text model alone": metrics(D["y"], (sig[:, 0] >= .5).astype(int), sig[:, 0]),
        "5. Our link model alone": metrics(D["y"], (sig[:, 1] >= .5).astype(int), sig[:, 1]),
        "6. Our sender model alone": metrics(D["y"], (sig[:, 2] >= .5).astype(int), sig[:, 2]),
        "7. OUR FUSION (text + link + sender)": metrics(D["y"], (fused >= bundle["thr_phish"]).astype(int), fused),
    }
    f1_ = fusion_v1.predict_proba(sig)[:, 1]
    out["7b. Fusion tuned on same-source validation (rejected)"] = metrics(D["y"], (f1_ >= thr_v1).astype(int), f1_)
    pred = fused >= bundle["thr_phish"]
    lab = np.where(pred, "Phishing", np.where(fused >= bundle["thr_susp"], "Suspicious", "Safe"))
    out["three_way"] = {("phishing" if y else "legit"): {l: int(((D["y"] == y) & (lab == l)).sum())
                                                         for l in ["Safe", "Suspicious", "Phishing"]} for y in (0, 1)}
    out["recall_by_style"] = {s: float(pred[(D["style"] == s)].mean()) for s in ["classic", "ai"]}
    out["rule_recall_by_style"] = {s: float(rule_pred(D)[(D["style"] == s)].mean()) for s in ["classic", "ai"]}
    out["n"] = len(D["y"])
    return out


results = {"test_same_source_A": evaluate(TE_A), "test_new_source_B": evaluate(B),
           "thresholds": {"phishing": bundle["thr_phish"], "suspicious": bundle["thr_susp"]},
           "fusion_weights": dict(zip(["text", "link", "sender"], bundle["fusion"].coef_[0].round(2).tolist()))}

# ---- speed of the full pipeline (raw email in -> label + reasons out) ----
raws = [r[0] for r in data.load("data/source_B.csv")[:300]]
predict._bundle = None
predict.analyze(raws[0])
t = time.perf_counter()
out = [predict.analyze(r) for r in raws]
results["avg_ms_per_email"] = round((time.perf_counter() - t) * 1000 / len(raws), 1)
results["label_counts_B_sample"] = {l: sum(o["label"] == l for o in out) for l in ["Safe", "Suspicious", "Phishing"]}
results["sizes"] = {"train": len(TR["y"]), "val_same_source": len(VA["y"]), "val_new_source": len(BV["y"]), "test_A": len(TE_A["y"]), "test_B": len(B["y"])}

# ---- cross-check: single-email API gives same score as batch pipeline ----
chk = predict.analyze(data.load("data/source_A.csv")[int(i_te[0])][0])["score"]
bat = float(bundle["fusion"].predict_proba(predict.signals(bundle, TE_A["text"][:1], TE_A["L"][:1], TE_A["S"][:1], TE_A["H"][:1]))[0, 1])
assert abs(chk - bat) < 1e-3, (chk, bat)

json.dump(results, open("results/metrics.json", "w"), indent=2, default=float)

# ---- print + chart ----
for name in ["test_same_source_A", "test_new_source_B"]:
    print(f"\n== {name} (n={results[name]['n']}) ==")
    print(f"{'method':50s} {'prec':>6} {'recall':>6} {'F1':>6} {'FPR':>6} {'AUC':>6}")
    for m, v in results[name].items():
        if isinstance(v, dict) and "f1" in v:
            auc = f"{v['auc']:.3f}" if v["auc"] is not None else "  -"
            print(f"{m:50s} {v['precision']:6.3f} {v['recall']:6.3f} {v['f1']:6.3f} {v['fpr']:6.3f} {auc:>6}")
    print("recall by style (fusion):", {k: round(x, 3) for k, x in results[name]["recall_by_style"].items()},
          "| keyword rule:", {k: round(x, 3) for k, x in results[name]["rule_recall_by_style"].items()})
for name in ["test_same_source_A", "test_new_source_B"]:
    print(name, "three-way labels:", results[name]["three_way"])
print("\nURL thresholds:", bundle["thr_url_phish"], bundle["thr_url_susp"])
print("\nthresholds:", results["thresholds"], "| fusion weights:", results["fusion_weights"])
print("avg ms/email:", results["avg_ms_per_email"], "| sizes:", results["sizes"])

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [m for m in results["test_same_source_A"] if m[0].isdigit() and not m.startswith("7b")]
    fig, ax = plt.subplots(figsize=(9, 4.5))
    w = 0.38
    ax.barh(np.arange(len(names)) + w / 2, [results["test_same_source_A"][m]["f1"] for m in names], w, label="Same source (A)")
    ax.barh(np.arange(len(names)) - w / 2, [results["test_new_source_B"][m]["f1"] for m in names], w, label="New source (B)")
    ax.set_yticks(range(len(names))); ax.set_yticklabels([m[3:] for m in names], fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("F1-score"); ax.set_xlim(0.5, 1.0); ax.legend(); ax.set_title("F1-score by method")
    plt.tight_layout(); plt.savefig("results/f1_comparison.png", dpi=130)
except Exception as e:
    print("chart skipped:", e)
