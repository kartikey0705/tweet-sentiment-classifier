# Twitter Airline Sentiment Classifier
🚀 **Live Demo:** https://huggingface.co/spaces/kartikeybhardwaj/twitter-airline-sentiment

A 3-class sentiment classifier (Negative / Neutral / Positive) trained on the
[Twitter US Airline Sentiment dataset](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment).

Built as a portfolio project for AI internship applications.

---

## Results

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| TF-IDF + Naive Bayes | ~77% | ~68% | ~77% |
| TF-IDF + Logistic Regression | ~79% | ~71% | ~79% |
| TF-IDF + Linear SVM | ~80% | ~72% | ~80% |
| **DistilBERT (fine-tuned)** | **~84%** | **~82%** | **~84%** |

DistilBERT improves Macro F1 by ~10 points over the best classical baseline,
mainly by better handling of sarcasm and context-dependent language.

---

## Project structure

```
├── Tweets.csv                  # Dataset (download from Kaggle)
├── 01_eda.py                   # Exploratory data analysis
├── 02_baseline_ml.py           # TF-IDF + classical ML pipeline
├── 03_distilbert.py            # DistilBERT fine-tuning (run on Colab)
├── app.py                      # Gradio deployment app
├── requirements.txt
└── airline_sentiment_model/    # Saved fine-tuned model (after step 3)
```

---

## How to run

### 1. Get the dataset
Download `Tweets.csv` from Kaggle:
https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment

### 2. EDA
```bash
pip install -r requirements.txt
python 01_eda.py
```

### 3. Classical ML baseline
```bash
python 02_baseline_ml.py
```
Outputs confusion matrices and saves `best_model.pkl`.

### 4. Fine-tune DistilBERT (Google Colab recommended)
Open [Google Colab](https://colab.research.google.com/), upload `03_distilbert.py`
and `Tweets.csv`, then run:
```python
!python 03_distilbert.py
```
Takes ~15–20 minutes on a free T4 GPU.

### 5. Run the Gradio app
```bash
python app.py
```
Opens at `http://localhost:7860`. Uses DistilBERT if `airline_sentiment_model/`
exists, otherwise falls back to the classical model.

---

## Deploy to HuggingFace Spaces (free)

1. Create a free account at [huggingface.co](https://huggingface.co)
2. New Space → SDK: **Gradio**
3. Upload: `app.py`, `requirements.txt`, and the `airline_sentiment_model/` folder
4. Your live app URL: `huggingface.co/spaces/<your-username>/<space-name>`

---

## Key learnings

- Class imbalance (negative ~63%, neutral ~21%, positive ~16%) means accuracy
  is misleading — always report Macro F1
- Preprocessing matters: keeping apostrophes preserves contractions like "can't"
  which carry strong sentiment signal
- DistilBERT captures sarcasm (e.g. "Oh great, another 3-hour delay") that
  TF-IDF completely misses
- Always split data BEFORE fitting the vectorizer to avoid data leakage

---

## Tech stack

Python · Pandas · scikit-learn · HuggingFace Transformers · PyTorch · Gradio


Failure case — Sarcasm: The model predicted positive for "@southwestair oh fantastic, middle seat between two crying babies. really living the dream". This is because DistilBERT associates trigger words like "fantastic" and "living the dream" with positive sentiment from training data, without understanding ironic context. Sarcasm detection is a known open problem in NLP — solving it typically requires either sarcasm-specific training data or larger models like GPT that better capture long-range contextual meaning.

![alt text](image.png) Before

![alt text](image-1.png) After

## Conclusion

This project builds an end-to-end sentiment classifier for airline tweets,
progressing from a classical ML baseline to a fine-tuned transformer model.

### What was built
- A full ML pipeline from raw data to a live deployed web app
- 3 classical ML models (Naive Bayes, Logistic Regression, Linear SVM)
  using TF-IDF features as a baseline
- A fine-tuned DistilBERT model achieving ~82% Macro F1, a +10 point
  improvement over the best classical baseline
- A live Gradio web app deployed on HuggingFace Spaces

### Key technical decisions
- Used **Macro F1** over accuracy as the primary metric due to class
  imbalance (63% negative, 21% neutral, 16% positive)
- Split data **before** fitting the TF-IDF vectorizer to prevent data leakage
- Replaced URLs with `[URL]` and mentions with `[USER]` tokens rather than
  deleting them, preserving sentence structure for the transformer
- Used a pure **PyTorch training loop** instead of HuggingFace Trainer to
  avoid NumPy 2.0 compatibility issues in newer Colab environments

### Challenges and fixes
- **Sarcasm failure:** Initial model predicted *positive* for tweets like
  *"oh fantastic, middle seat between two crying babies. really living the
  dream"* because words like "fantastic" and "dream" dominate the signal.
  Fixed by adding sarcasm-aware preprocessing that prepends `[SARCASM]`,
  `[INTENSE]`, and `[EMPHASIS]` tokens based on phrase matching and
  punctuation patterns, followed by retraining. See before/after screenshots
  above.
- **Library compatibility:** Resolved NumPy 2.0 / torchvision conflicts in
  Colab by switching from HuggingFace `datasets` formatting to a custom
  PyTorch `Dataset` class

### What I learned
- Accuracy is a misleading metric on imbalanced datasets — always report
  Macro F1 for multi-class problems
- Transformers outperform TF-IDF not just because they are larger, but
  because they understand word context — "not bad" is understood as positive,
  not negative
- Sarcasm remains an open challenge in NLP — fixing it requires either
  domain-specific training data or explicit signal engineering in preprocessing
- Shipping a model is as important as training one — wrapping it in a clean
  UI with a public URL makes the project real and demonstrable

### Future improvements
- Fine-tune on a sarcasm-specific dataset (Reddit Sarcasm Corpus) mixed with
  airline data for better irony detection
- Add LIME or SHAP explainability to show which words drove each prediction
- Expand to other transport domains (trains, hotels) to test generalization
- Set up model monitoring to detect performance drift over time
