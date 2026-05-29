"""
Step 1 — Exploratory Data Analysis
Twitter US Airline Sentiment Dataset

How to run:
  1. Download dataset from Kaggle:
     https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
  2. Place 'Tweets.csv' in the same folder as this file
  3. Run: python 01_eda.py
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import Counter
import re
import warnings
warnings.filterwarnings("ignore")

# ── Load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv("Tweets.csv")
print("Dataset shape:", df.shape)
print("\nColumns:", df.columns.tolist())
print("\nFirst 3 rows:")
print(df[["airline_sentiment", "airline", "text"]].head(3))

# Keep only what we need
df = df[["airline_sentiment", "airline", "text", "airline_sentiment_confidence"]].copy()
df.dropna(subset=["text", "airline_sentiment"], inplace=True)
print(f"\nAfter cleanup: {len(df)} rows")

# ── 1. Class distribution ──────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13, 4))
fig.suptitle("Twitter US Airline Sentiment — EDA", fontsize=14, fontweight="bold")

sentiment_counts = df["airline_sentiment"].value_counts()
colors = {"negative": "#E24B4A", "neutral": "#888780", "positive": "#639922"}
bar_colors = [colors[s] for s in sentiment_counts.index]

axes[0].bar(sentiment_counts.index, sentiment_counts.values, color=bar_colors, edgecolor="white", linewidth=0.5)
axes[0].set_title("Class distribution", fontsize=12)
axes[0].set_ylabel("Count")
for i, (label, val) in enumerate(zip(sentiment_counts.index, sentiment_counts.values)):
    pct = val / len(df) * 100
    axes[0].text(i, val + 50, f"{val}\n({pct:.1f}%)", ha="center", fontsize=10)

# ── 2. Sentiment per airline ───────────────────────────────────────────────────
airline_sent = df.groupby(["airline", "airline_sentiment"]).size().unstack(fill_value=0)
airline_sent_pct = airline_sent.div(airline_sent.sum(axis=1), axis=0) * 100
airline_sent_pct[["negative", "neutral", "positive"]].plot(
    kind="bar", ax=axes[1], color=[colors["negative"], colors["neutral"], colors["positive"]],
    edgecolor="white", linewidth=0.4
)
axes[1].set_title("Sentiment breakdown by airline", fontsize=12)
axes[1].set_ylabel("Percentage (%)")
axes[1].set_xlabel("")
axes[1].tick_params(axis="x", rotation=30)
axes[1].legend(title="Sentiment", fontsize=9)

plt.tight_layout()
plt.savefig("eda_class_distribution.png", dpi=150, bbox_inches="tight")
print("\nSaved: eda_class_distribution.png")
plt.close()

# ── 3. Text length distribution ────────────────────────────────────────────────
df["text_length"] = df["text"].str.len()
df["word_count"] = df["text"].str.split().str.len()

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
for sentiment, color in colors.items():
    subset = df[df["airline_sentiment"] == sentiment]["text_length"]
    axes[0].hist(subset, bins=40, alpha=0.6, label=sentiment, color=color)
axes[0].set_title("Text length distribution by sentiment", fontsize=12)
axes[0].set_xlabel("Character count")
axes[0].set_ylabel("Frequency")
axes[0].legend()

for sentiment, color in colors.items():
    subset = df[df["airline_sentiment"] == sentiment]["word_count"]
    axes[1].hist(subset, bins=25, alpha=0.6, label=sentiment, color=color)
axes[1].set_title("Word count distribution by sentiment", fontsize=12)
axes[1].set_xlabel("Word count")
axes[1].set_ylabel("Frequency")
axes[1].legend()

plt.tight_layout()
plt.savefig("eda_text_length.png", dpi=150, bbox_inches="tight")
print("Saved: eda_text_length.png")
plt.close()

# ── 4. Top words per class ─────────────────────────────────────────────────────
def get_top_words(texts, n=20):
    stop_words = {
        "i", "me", "my", "the", "a", "an", "is", "it", "to", "and", "of",
        "for", "in", "on", "at", "you", "we", "are", "was", "be", "with",
        "have", "this", "that", "they", "he", "she", "im", "its", "so",
        "but", "not", "do", "rt", "amp", "http", "https", "co", "our",
        "your", "just", "get", "can", "will", "about", "all", "one", "no",
        "up", "more", "time", "had", "from", "or", "been", "their"
    }
    words = []
    for text in texts:
        text = re.sub(r"@\w+|http\S+|#\w+", "", str(text).lower())
        words.extend([w for w in re.findall(r"\b[a-z]{3,}\b", text) if w not in stop_words])
    return Counter(words).most_common(n)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, sentiment, color in zip(axes, ["negative", "neutral", "positive"],
                                 ["#E24B4A", "#888780", "#639922"]):
    texts = df[df["airline_sentiment"] == sentiment]["text"]
    top = get_top_words(texts, n=15)
    words, counts = zip(*top)
    ax.barh(list(reversed(words)), list(reversed(counts)), color=color, alpha=0.85)
    ax.set_title(f"Top words — {sentiment}", fontsize=12)
    ax.set_xlabel("Frequency")

plt.suptitle("Most frequent words per sentiment class", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("eda_top_words.png", dpi=150, bbox_inches="tight")
print("Saved: eda_top_words.png")
plt.close()

# ── 5. Summary stats ───────────────────────────────────────────────────────────
print("\n── Summary stats ───────────────────────────────")
print(df.groupby("airline_sentiment")[["text_length", "word_count"]].mean().round(1))
print(f"\nTotal tweets: {len(df)}")
print(f"Unique airlines: {df['airline'].nunique()}")
print(f"Class imbalance ratio (neg:pos): {sentiment_counts['negative']/sentiment_counts['positive']:.1f}:1")
print("\nEDA complete. Check the saved PNG files.")
