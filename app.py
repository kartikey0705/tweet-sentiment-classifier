"""
Step 4 — Gradio App (FINAL FIXED VERSION)
Compatible with Gradio 6.x

How to run locally:
  python app.py
  Open: http://localhost:7860

Deploy to HuggingFace Spaces:
  Upload: app.py + requirements.txt + airline_sentiment_model/ folder
"""

import gradio as gr
import re
import os
import torch
from transformers import pipeline as hf_pipeline

# ── Load model ─────────────────────────────────────────────────────────────────
USE_BERT = os.path.exists("./airline_sentiment_model")

if USE_BERT:
    print("Loading DistilBERT model...")
    classifier = hf_pipeline(
        "text-classification",
        model="./airline_sentiment_model",
        tokenizer="./airline_sentiment_model",
        device=0 if torch.cuda.is_available() else -1,
        top_k=None
    )
    MODEL_LABEL = "DistilBERT (fine-tuned on 11k tweets)"
    print("DistilBERT loaded.")
else:
    import pickle
    print("Loading classical ML model...")
    with open("best_model.pkl", "rb") as f:
        classical_model = pickle.load(f)
    MODEL_LABEL = "TF-IDF + Logistic Regression"
    print("Classical model loaded.")

# ── Preprocessing ──────────────────────────────────────────────────────────────
def clean_text(text):
    text = str(text)

    # Flag sarcasm signals BEFORE removing punctuation
    if text.count('!') >= 2 or text.count('?') >= 2:
        text = "[INTENSE] " + text
    if len(re.findall(r'\b[A-Z]{3,}\b', text)) >= 1:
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

# ── Prediction ─────────────────────────────────────────────────────────────────
EMOJI  = {"negative": "😠", "neutral": "😐", "positive": "😊"}
COLOR  = {"negative": "#FCEBEB", "neutral": "#F1EFE8", "positive": "#EAF3DE"}
TCOLOR = {"negative": "#791F1F", "neutral": "#444441", "positive": "#27500A"}

def predict_sentiment(text):
    if not text or not text.strip():
        return "<p style='color:gray;text-align:center'>Enter a tweet above</p>", {}

    cleaned = clean_text(text)

    if USE_BERT:
        results = classifier(cleaned)[0]
        scores  = {r["label"]: float(r["score"]) for r in results}
    else:
        probs  = classical_model.predict_proba([cleaned])[0]
        scores = {c: float(p) for c, p in zip(classical_model.classes_, probs)}

    predicted  = max(scores, key=scores.get)
    confidence = scores[predicted]

    result_html = f"""
    <div style="background:{COLOR[predicted]};border-radius:12px;
                padding:20px;text-align:center;margin:4px 0;">
      <div style="font-size:2.5rem">{EMOJI[predicted]}</div>
      <div style="font-size:1.4rem;font-weight:600;color:{TCOLOR[predicted]};
                  text-transform:capitalize;margin-top:4px">{predicted}</div>
      <div style="font-size:0.95rem;color:{TCOLOR[predicted]};
                  opacity:0.75;margin-top:2px">Confidence: {confidence:.1%}</div>
    </div>
    """

    label_map  = {"negative": "Negative 😠", "neutral": "Neutral 😐", "positive": "Positive 😊"}
    bar_scores = {label_map[k]: v for k, v in scores.items()}

    return result_html, bar_scores

# ── Example tweets ─────────────────────────────────────────────────────────────
examples = [
    "@united my flight was delayed 4 hours and nobody informed us. absolutely terrible!",
    "@southwestair just landed in Dallas, smooth flight and friendly crew as always",
    "@americanair is my flight to Chicago still on time?",
    "@delta lost my luggage AGAIN. this is the third time this year. completely unacceptable",
    "@virginamerica the wifi on this flight is actually working great, loving it!",
    "@united can someone help me with my rebooking? need to change my flight",
]

# ── Gradio UI (Gradio 6.x compatible) ─────────────────────────────────────────
with gr.Blocks(title="Airline Sentiment Classifier") as demo:

    gr.Markdown("""
    # ✈️ Twitter Airline Sentiment Classifier
    Classifies airline tweets as **Negative**, **Neutral**, or **Positive**.
    Built with the [Twitter US Airline Sentiment dataset](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment).
    """)

    with gr.Row():
        with gr.Column(scale=2):
            text_input = gr.Textbox(
                label="Tweet text",
                placeholder="e.g. @united my flight was delayed for 3 hours...",
                lines=3
            )
            with gr.Row():
                submit_btn = gr.Button("Analyse sentiment", variant="primary")
                clear_btn  = gr.Button("Clear")

            gr.Examples(examples=examples, inputs=text_input, label="Example tweets")

        with gr.Column(scale=2):
            result_html     = gr.HTML(label="Prediction")
            confidence_bar  = gr.Label(label="Confidence scores", num_top_classes=3)

    gr.Markdown(f"**Model:** {MODEL_LABEL} | **Metric:** ~82% Macro F1 on held-out test set")

    # ── Event handlers ─────────────────────────────────────────────────────────
    submit_btn.click(
        fn=predict_sentiment,
        inputs=text_input,
        outputs=[result_html, confidence_bar]
    )
    text_input.submit(
        fn=predict_sentiment,
        inputs=text_input,
        outputs=[result_html, confidence_bar]
    )
    clear_btn.click(
        fn=lambda: ("", {}),
        outputs=[result_html, confidence_bar]
    )

if __name__ == "__main__":
    demo.launch()
