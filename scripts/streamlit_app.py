from pathlib import Path
import sys
import joblib
import pandas as pd
import numpy as np
import streamlit as st
import altair as alt

project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.preprocess import preprocess_series

MODEL_PATH = project_root / "models" / "tfidf_nb.joblib"

st.set_page_config(page_title="News Article Categorizer", layout="wide", page_icon="📰")
st.markdown(
    """
    <style>
      .app-header {display:flex;align-items:center;gap:12px;}
      .app-title {font-size:28px;font-weight:700;margin-bottom:0}
      .app-sub {color:#6c757d;margin-top:0;margin-bottom:8px}
      .card {padding:12px;border-radius:8px;background:#ffffff;border:1px solid #eee}
      .pred-badge {font-size:18px;padding:8px 12px;border-radius:8px;background:#f1f5f9}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="app-header"><div><h1 class="app-title">News Article Categorizer</h1>'
    '<div class="app-sub">Quickly classify news into Business, Sports, Politics, Technology, or Entertainment</div></div></div>',
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Controls")
    show_raw = st.checkbox("Show original & cleaned text", value=False)
    example_choice = st.selectbox(
        "Try an example",
        ("— choose example —", "Sports: match report", "Politics: speech excerpt", "Tech: product launch", "Entertainment: TV review"),
    )
    st.markdown("---")
    st.write("Model")
    st.write(str(MODEL_PATH.name) if MODEL_PATH.exists() else "No model found")
    st.caption("If you retrain the model, place the new joblib file into models/ to use it here.")
    st.markdown("---")
    st.write("About")
    st.write("Lightweight TF‑IDF + MultinomialNB model — fast and interpretable for demos.")

if not MODEL_PATH.exists():
    st.error(f"No model found at {MODEL_PATH}. Run the training script (run_demo.py) first.")
    st.stop()

try:
    model = joblib.load(MODEL_PATH)
except Exception as e:
    st.error(f"Failed to load model: {e}")
    st.stop()

left, right = st.columns([2, 1])

with left:
    st.subheader("Single article prediction")
    sample_texts = {
        "Sports: match report": "The home team dominated the second half, scoring two late goals to secure the victory.",
        "Politics: speech excerpt": "The minister outlined a new policy that will focus on economic recovery and job creation.",
        "Tech: product launch": "The company unveiled its next-generation smartphone with an AI-powered camera and longer battery life.",
        "Entertainment: TV review": "The actor's performance was a highlight, delivering comedic timing and emotional depth throughout the episode.",
    }
    default_text = ""
    if example_choice in sample_texts:
        default_text = sample_texts[example_choice]

    if "input_text" not in st.session_state:
        st.session_state["input_text"] = default_text

    def clear_input():
        st.session_state["input_text"] = ""

    text = st.text_area("Paste article text here", value=st.session_state.get("input_text", ""), height=240, placeholder="Paste the article body (not a URL)...", key="input_text")

    cols = st.columns([1, 1, 1])
    with cols[0]:
        if st.button("Predict"):
            if not text.strip():
                st.warning("Please paste article text.")
            else:
                with st.spinner("Preprocessing and predicting..."):
                    clean = preprocess_series(pd.Series([text])).iloc[0]
                    pred = model.predict([clean])[0]
                    st.success(f"Predicted category: {pred}")
                    if hasattr(model, "predict_proba"):
                        probs = model.predict_proba([clean])[0]
                        prob_df = pd.DataFrame({"category": model.classes_, "probability": probs})
                        prob_df = prob_df.sort_values("probability", ascending=False)
                        top = prob_df.iloc[0]
                        st.markdown(f"<div class='card'><strong class='pred-badge'>Top: {top['category']} — {top['probability']*100:.1f}%</strong></div>", unsafe_allow_html=True)
                        chart = alt.Chart(prob_df).mark_bar().encode(
                            x=alt.X("probability:Q", axis=alt.Axis(format='.0%')),
                            y=alt.Y("category:N", sort='-x'),
                            color=alt.Color("probability:Q", scale=alt.Scale(scheme="greens"))
                        ).properties(height=200)
                        st.altair_chart(chart, use_container_width=True)
                    if show_raw:
                        st.markdown("**Original text**")
                        st.write(text)
                        st.markdown("**Cleaned text used for prediction**")
                        st.write(clean)

    with cols[1]:
        st.button("Clear", on_click=clear_input)
    with cols[2]:
        st.download_button("Download sample CSV", pd.DataFrame({"text": list(sample_texts.values())}).to_csv(index=False).encode("utf-8"), "sample_texts.csv", "text/csv")

with right:
    st.subheader("Model summary")
    st.metric("Model type", "TF‑IDF + MultinomialNB")
    if hasattr(model, "classes_"):
        st.write("Classes:", ", ".join(model.classes_))
    st.markdown("### Tips")
    st.write("- Paste the full article body for better results.")
    st.write("- For many articles, upload a CSV with a column named 'text'.")
    st.info("The app uses the same preprocessing pipeline as training (tokenization, lemmatization, stopword removal).")

st.markdown("---")
st.subheader("Batch prediction (CSV)")
st.write("Upload a CSV with a 'text' column. The app will return predicted categories and confidence scores.")
uploaded = st.file_uploader("Upload CSV", type=["csv"], key="batch")

def _read_csv_with_fallback(uploaded_file):
    import io
    encodings = ["utf-8", "utf-8-sig", "latin1", "cp1252"]
    raw = uploaded_file.getvalue()
    for enc in encodings:
        try:
            return pd.read_csv(io.StringIO(raw.decode(enc)))
        except Exception:
            continue
    try:
        return pd.read_csv(io.StringIO(raw.decode("utf-8", errors="replace")))
    except Exception as e:
        raise e

if uploaded is not None:
    try:
        df = _read_csv_with_fallback(uploaded)
        if "text" not in df.columns:
            st.error("CSV must contain a column named 'text'.")
        else:
            with st.spinner("Preprocessing and predicting..."):
                df["clean_text"] = preprocess_series(df["text"].astype(str))
                preds = model.predict(df["clean_text"])
                df["predicted_category"] = preds
                if hasattr(model, "predict_proba"):
                    probs = model.predict_proba(df["clean_text"])
                    prob_cols = [f"prob_{c}" for c in model.classes_]
                    probs_df = pd.DataFrame(probs, columns=prob_cols, index=df.index)
                    df = pd.concat([df, probs_df], axis=1)
            st.success("Done — preview below")
            st.dataframe(df.head(50))
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("Download predictions CSV", csv, "predictions.csv", "text/csv")
    except UnicodeDecodeError:
        st.error("Failed to decode the uploaded file. Please re-save the CSV using UTF-8 encoding and try again.")
    except Exception as e:
        st.error(f"Failed to process file: {e}")

st.markdown("---")
st.caption("For production use, serve the model behind an API and add authentication, logging and monitoring.")