
import pandas as pd
import numpy as np
import re, os
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_scheduler
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings("ignore")

# ── Config ─────────────────────────────────────────────────────────────────────
MODEL_NAME   = "distilbert-base-uncased"
MAX_LENGTH   = 128
BATCH_SIZE   = 32
EPOCHS       = 3
LR           = 2e-5
OUTPUT_DIR   = "./airline_sentiment_model"
LABEL2ID     = {"negative": 0, "neutral": 1, "positive": 2}
ID2LABEL     = {0: "negative", 1: "neutral", 2: "positive"}
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {DEVICE}")

# ── Load data ──────────────────────────────────────────────────────────────────
df = pd.read_csv("Tweets.csv")[["airline_sentiment","text"]].dropna()
df = df[df["airline_sentiment"].isin(LABEL2ID)]
print(f"Loaded {len(df)} tweets")

def clean(text):
    text = str(text)

    if text.count('!') >= 2 or text.count('?') >= 2:
        text = "[INTENSE] " + text
    if len(re.findall(r'[A-Z]{3,}', text)) >= 1:
        text = "[EMPHASIS] " + text
    sarcasm_phrases = [
        "living the dream", "just great", "oh fantastic", "oh wonderful",
        "oh perfect", "just perfect", "so helpful", "wow thanks",
        "great job", "well done", "oh great", "just my luck",
        "love how", "love when", "thanks for nothing"
    ]
    for phrase in sarcasm_phrases:
        if phrase in text.lower():
            text = "[SARCASM] " + text
            break

    text = re.sub(r"http\S+|www\S+", "[URL]", text)
    text = re.sub(r"@\w+", "[USER]", text)
    return re.sub(r"\s+", " ", text).strip()

df["text"] = df["text"].apply(clean)
df["label"] = df["airline_sentiment"].map(LABEL2ID)

train_df, temp = train_test_split(df, test_size=0.2, random_state=42, stratify=df["label"])
val_df, test_df = train_test_split(temp, test_size=0.5, random_state=42, stratify=temp["label"])
print(f"Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")

# ── Tokenizer ──────────────────────────────────────────────────────────────────
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# ── Pure PyTorch Dataset (avoids HuggingFace datasets/numpy bug) ───────────────
class TweetDataset(Dataset):
    def __init__(self, texts, labels):
        enc = tokenizer(
            list(texts), truncation=True,
            padding="max_length", max_length=MAX_LENGTH, return_tensors="pt"
        )
        self.input_ids      = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels         = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids":      self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels":         self.labels[idx]
        }

print("Tokenizing... (takes ~30 seconds)")
train_ds = TweetDataset(train_df["text"].values, train_df["label"].values)
val_ds   = TweetDataset(val_df["text"].values,   val_df["label"].values)
test_ds  = TweetDataset(test_df["text"].values,  test_df["label"].values)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_ds,   batch_size=BATCH_SIZE)
test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE)
print("Tokenizing done.")

# ── Model ──────────────────────────────────────────────────────────────────────
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME, num_labels=3, id2label=ID2LABEL, label2id=LABEL2ID,
    ignore_mismatched_sizes=True
).to(DEVICE)
print(f"Model loaded — {sum(p.numel() for p in model.parameters()):,} parameters")

optimizer = AdamW(model.parameters(), lr=LR, weight_decay=0.01)
total_steps = len(train_loader) * EPOCHS
scheduler = get_scheduler("linear", optimizer=optimizer,
                           num_warmup_steps=int(0.1*total_steps),
                           num_training_steps=total_steps)

# ── Training loop ──────────────────────────────────────────────────────────────
def evaluate(loader):
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in loader:
            ids  = batch["input_ids"].to(DEVICE)
            mask = batch["attention_mask"].to(DEVICE)
            labs = batch["labels"].to(DEVICE)
            out  = model(input_ids=ids, attention_mask=mask)
            preds = out.logits.argmax(-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labs.cpu().numpy())
    return (np.array(all_preds), np.array(all_labels))

best_f1 = 0
print("\nStarting training...")
for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    for step, batch in enumerate(train_loader):
        ids  = batch["input_ids"].to(DEVICE)
        mask = batch["attention_mask"].to(DEVICE)
        labs = batch["labels"].to(DEVICE)
        out  = model(input_ids=ids, attention_mask=mask, labels=labs)
        loss = out.loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step(); scheduler.step(); optimizer.zero_grad()
        total_loss += loss.item()
        if (step+1) % 100 == 0:
            print(f"  Epoch {epoch+1} step {step+1}/{len(train_loader)} — loss: {total_loss/(step+1):.4f}")

    preds, labels = evaluate(val_loader)
    f1 = f1_score(labels, preds, average="macro")
    acc = (preds == labels).mean()
    print(f"Epoch {epoch+1}/{EPOCHS} — val_accuracy: {acc:.4f}  val_macro_f1: {f1:.4f}")

    if f1 > best_f1:
        best_f1 = f1
        model.save_pretrained(OUTPUT_DIR)
        tokenizer.save_pretrained(OUTPUT_DIR)
        print(f"  ✓ Best model saved (macro_f1={f1:.4f})")

# ── Final test evaluation ──────────────────────────────────────────────────────
print("\n── Test set results ──────────────────────────────────────────")
preds, labels = evaluate(test_loader)
print(classification_report(labels, preds, target_names=["negative","neutral","positive"]))
print(f"Final Macro F1: {f1_score(labels, preds, average='macro'):.4f}")

# ── Confusion matrix ───────────────────────────────────────────────────────────
cm = confusion_matrix(labels, preds)
cm_pct = cm.astype(float) / cm.sum(axis=1, keepdims=True) * 100
fig, ax = plt.subplots(figsize=(6,5))
sns.heatmap(cm_pct, annot=True, fmt=".1f", ax=ax, cmap="Blues",
            xticklabels=["negative","neutral","positive"],
            yticklabels=["negative","neutral","positive"])
ax.set_title(f"DistilBERT — Test Confusion Matrix"); ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
plt.tight_layout(); plt.savefig("confusion_matrix_distilbert.png", dpi=150)
print("Saved: confusion_matrix_distilbert.png")

# ── Quick demo ─────────────────────────────────────────────────────────────────
print("\n── Quick demo ────────────────────────────────────────────────")
from transformers import pipeline as hf_pipeline
clf = hf_pipeline("text-classification", model=OUTPUT_DIR, tokenizer=OUTPUT_DIR,
                  device=0 if torch.cuda.is_available() else -1)
for tweet in [
    "@united delayed 3 hours no explanation at all absolutely terrible",
    "@delta smooth flight friendly crew loved it thank you",
    "@americanair is my flight to chicago on time today"
]:
    r = clf(tweet)[0]
    print(f"  [{r['label'].upper():8s}] {r['score']:.2f}  {tweet[:65]}")

print("\nDone! Model saved to:", OUTPUT_DIR)
