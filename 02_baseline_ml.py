"""
Step 2 — Classical ML Baseline
TF-IDF + Logistic Regression / SVM / Naive Bayes

How to run:
  python 02_baseline_ml.py

Outputs:
  - Prints classification reports for 3 models
  - Saves confusion matrix plots
  - Saves best model as best_model.pkl
"""

import pandas as pd
import numpy as np
import re
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix,
    f1_score, accuracy_score
)

# ── Load & prepare data ────────────────────────────────────────────────────────
df = pd.read_csv("Tweets.csv")
df = df[["airline_sentiment", "text"]].dropna()
print(f"Loaded {len(df)} tweets | Classes: {df['airline_sentiment'].value_counts().to_dict()}")

# ── Text preprocessing ─────────────────────────────────────────────────────────
def preprocess(text):
    text = str(text).lower()
    text = re.sub(r"@\w+", "", text)           # remove mentions
    text = re.sub(r"http\S+|www\S+", "", text)  # remove URLs
    text = re.sub(r"#(\w+)", r"\1", text)       # keep hashtag text
    text = re.sub(r"[^a-z\s']", " ", text)      # keep letters + apostrophes
    # Expand common contractions — do NOT just remove them
    contractions = {
        "can't": "cannot", "won't": "will not", "isn't": "is not",
        "aren't": "are not", "wasn't": "was not", "weren't": "were not",
        "don't": "do not", "doesn't": "does not", "didn't": "did not",
        "it's": "it is", "i'm": "i am", "i've": "i have",
        "i'll": "i will", "they're": "they are", "you're": "you are"
    }
    for contraction, expansion in contractions.items():
        text = text.replace(contraction, expansion)
    text = re.sub(r"\s+", " ", text).strip()
    return text

df["clean_text"] = df["text"].apply(preprocess)
print("Preprocessing done.")

# ── Train/test split ───────────────────────────────────────────────────────────
# IMPORTANT: Split BEFORE fitting any vectorizer to avoid data leakage
X = df["clean_text"]
y = df["airline_sentiment"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {len(X_train)} | Test: {len(X_test)}")

# ── Define models ──────────────────────────────────────────────────────────────
# TfidfVectorizer is inside each pipeline — fitted only on X_train
tfidf_params = dict(
    max_features=20000,
    ngram_range=(1, 2),      # unigrams + bigrams
    sublinear_tf=True,        # apply log normalization
    min_df=3,                 # ignore very rare words
    strip_accents="unicode"
)

models = {
    "Logistic Regression": Pipeline([
        ("tfidf", TfidfVectorizer(**tfidf_params)),
        ("clf", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced"))
    ]),
    "Linear SVM": Pipeline([
        ("tfidf", TfidfVectorizer(**tfidf_params)),
        ("clf", LinearSVC(C=0.5, max_iter=2000, class_weight="balanced"))
    ]),
    "Naive Bayes": Pipeline([
        ("tfidf", TfidfVectorizer(**tfidf_params, use_idf=False)),
        ("clf", MultinomialNB(alpha=0.1))
    ]),
}

# ── Train & evaluate ───────────────────────────────────────────────────────────
results = {}
label_order = ["negative", "neutral", "positive"]

for name, pipeline in models.items():
    print(f"\n{'─'*55}")
    print(f"  {name}")
    print(f"{'─'*55}")

    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average="macro")
    weighted_f1 = f1_score(y_test, y_pred, average="weighted")

    print(f"  Accuracy:    {acc:.4f}")
    print(f"  Macro F1:    {macro_f1:.4f}")
    print(f"  Weighted F1: {weighted_f1:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=label_order)}")

    results[name] = {
        "pipeline": pipeline,
        "acc": acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "y_pred": y_pred
    }

# ── Confusion matrices ─────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
fig.suptitle("Confusion matrices — classical ML models", fontsize=13, fontweight="bold")

for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res["y_pred"], labels=label_order)
    cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
    sns.heatmap(cm_pct, annot=True, fmt=".1f", ax=ax,
                xticklabels=label_order, yticklabels=label_order,
                cmap="Blues", linewidths=0.5, linecolor="white")
    ax.set_title(f"{name}\nMacro F1: {res['macro_f1']:.3f}", fontsize=11)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")

plt.tight_layout()
plt.savefig("confusion_matrices_baseline.png", dpi=150, bbox_inches="tight")
print("\nSaved: confusion_matrices_baseline.png")
plt.close()

# ── Model comparison bar chart ─────────────────────────────────────────────────
names = list(results.keys())
macro_f1s = [results[n]["macro_f1"] for n in names]
weighted_f1s = [results[n]["weighted_f1"] for n in names]
accs = [results[n]["acc"] for n in names]

x = np.arange(len(names))
width = 0.25
fig, ax = plt.subplots(figsize=(9, 5))
ax.bar(x - width, accs, width, label="Accuracy", color="#378ADD", alpha=0.85)
ax.bar(x, macro_f1s, width, label="Macro F1", color="#1D9E75", alpha=0.85)
ax.bar(x + width, weighted_f1s, width, label="Weighted F1", color="#7F77DD", alpha=0.85)
ax.set_xticks(x)
ax.set_xticklabels(names, fontsize=11)
ax.set_ylabel("Score")
ax.set_ylim(0.5, 0.9)
ax.set_title("Model comparison — classical ML", fontsize=12)
ax.legend()
ax.grid(axis="y", alpha=0.3)
for bars in ax.containers:
    ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=2)
plt.tight_layout()
plt.savefig("model_comparison_baseline.png", dpi=150, bbox_inches="tight")
print("Saved: model_comparison_baseline.png")
plt.close()

# ── Save best model ────────────────────────────────────────────────────────────
best_name = max(results, key=lambda n: results[n]["macro_f1"])
best_pipeline = results[best_name]["pipeline"]
with open("best_model.pkl", "wb") as f:
    pickle.dump(best_pipeline, f)
print(f"\nBest model: {best_name} (Macro F1: {results[best_name]['macro_f1']:.4f})")
print("Saved: best_model.pkl")

# ── Error analysis ─────────────────────────────────────────────────────────────
print("\n── Error analysis (Logistic Regression) ────────────────────────────")
lr_pred = results["Logistic Regression"]["y_pred"]
errors = X_test[lr_pred != y_test].reset_index(drop=True)
true_labels = y_test[lr_pred != y_test].reset_index(drop=True)
pred_labels = pd.Series(lr_pred[lr_pred != y_test] if hasattr(lr_pred, '__iter__') else
                        [p for p, t in zip(lr_pred, y_test) if p != t]).reset_index(drop=True)

# Manually align errors
test_df = pd.DataFrame({"text": X_test.values, "true": y_test.values, "pred": lr_pred})
errors_df = test_df[test_df["true"] != test_df["pred"]].head(10)
print(errors_df.to_string(index=False))
print(f"\nTotal errors: {len(errors_df)} shown of {(test_df['true'] != test_df['pred']).sum()}")
print("\nBaseline ML complete!")
