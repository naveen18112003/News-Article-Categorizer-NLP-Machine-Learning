from pathlib import Path
import sys
import joblib
import pandas as pd
import numpy as np
import streamlit as st

# make src importable
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.preprocess import preprocess_series

MODEL_PATH = project_root / "models" / "tfidf_nb.joblib"

st.set_page_config(page_title="News Article Categorizer", layout="wide")

st.title("News Article Categorizer")
st.write("Enter a news article (or upload a CSV) to predict category using the saved TF‑IDF + Naive Bayes model.")

if not MODEL_PATH.exists():
    st.error(f"Model not found at {MODEL_PATH}. Run the training script first (run_demo.py).")
    st.stop()

model = joblib.load(MODEL_PATH)

st.header("Single article prediction")
text = st.text_area("Paste article text here", height=200)
col1, col2 = st.columns([1, 1])
with col1:
    if st.button("Predict single article"):
        if not text.strip():
            st.warning("Please paste article text.")
        else:
            clean = preprocess_series(pd.Series([text])).iloc[0]
            pred = model.predict([clean])[0]
            st.metric("Predicted category", pred)
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba([clean])[0]
                dfp = pd.DataFrame({"category": model.classes_, "probability": probs})
                st.dataframe(dfp.sort_values("probability", ascending=False).reset_index(drop=True))
with col2:
    st.info("Tip: paste the article body (not URL). The app uses the same preprocessing as training.")

st.markdown("---")
st.header("Batch prediction (CSV)")
st.write("Upload a CSV with a column named 'text'. The app will add 'predicted_category' and probability columns.")
uploaded = st.file_uploader("Upload CSV", type=["csv"])
if uploaded is not None:
    try:
        df = pd.read_csv(uploaded)
        if "text" not in df.columns:
            st.error("CSV must contain a 'text' column.")
        else:
            st.info("Preprocessing...")
            df["clean_text"] = preprocess_series(df["text"].astype(str))
            st.info("Predicting...")
            preds = model.predict(df["clean_text"])
            df["predicted_category"] = preds
            if hasattr(model, "predict_proba"):
                probs = model.predict_proba(df["clean_text"])
                prob_cols = [f"prob_{c}" for c in model.classes_]
                probs_df = pd.DataFrame(probs, columns=prob_cols, index=df.index)
                df = pd.concat([df, probs_df], axis=1)
            st.success("Done — preview:")
            st.dataframe(df.head(50))
            csv = df.to_csv(index=False).encode("utf-8")
            st.download_button("Download predictions CSV", csv, "predictions.csv", "text/csv")
    except Exception as e:
        st.error(f"Failed to process uploaded file: {e}")

st.markdown("---")
st.write("Model path:", MODEL_PATH)
st.write("If you need a different model, place joblib file in the models/ folder or retrain with run_demo.py.")

# News Article Categorizer

# A friendly, easy-to-run project that classifies news articles into Business, Sports, Politics, Technology, and Entertainment. It uses simple NLP preprocessing, TF‑IDF / Bag‑of‑Words features, and a Multinomial Naive Bayes model — fast, interpretable, and great for demos or interviews.

# What this repo gives you
# - A ready pipeline to collect, clean, and balance news article data.
# - Training and evaluation scripts that compare BoW and TF‑IDF results.
# - A saved TF‑IDF + Naive Bayes model you can reuse.
# - A Streamlit app to try the model interactively (paste text or upload a CSV).

# Quick start (Windows PowerShell)
# 1. Open your workspace folder:
# ```powershell
# cd "C:\Users\navee\OneDrive\Desktop\GenAi+AgenticAi"
# ```

# 2. Install dependencies:
# ```powershell
# python -m pip install -r "News Article Categorizer\requirements.txt"
# python -m pip install feedparser newspaper3k requests lxml_html_clean joblib streamlit altair
# ```

# 3. (Optional) Gather ~500 articles and balance classes:
# ```powershell
# python "News Article Categorizer\scripts\collect_data.py" --mode rss --out "News Article Categorizer\data\expanded.csv" --balance --target-per-class 100
# ```
# Or use NewsAPI (set your key first):
# ```powershell
# $env:NEWSAPI_KEY = "YOUR_KEY"
# python "News Article Categorizer\scripts\collect_data.py" --mode newsapi --out "News Article Categorizer\data\expanded.csv" --newsapi-pages 5 --balance --target-per-class 100
# ```

# 4. Train and evaluate (demo):
# ```powershell
# python "News Article Categorizer\scripts\run_demo.py"
# ```

# 5. Launch the interactive UI:
# ```powershell
# python -m streamlit run "News Article Categorizer\scripts\streamlit_app.py"
# ```

# What to expect
# - Console output with accuracy, precision, recall, and F1 for both BoW and TF‑IDF.
# - A saved model at News Article Categorizer/models/tfidf_nb.joblib.
# - Streamlit UI where you can paste a single article or upload a CSV for batch predictions.

# Tips for better results
# - Aim for at least ~100 examples per class for reliable metrics.
# - Use stratified cross-validation and GridSearchCV to tune vectorizer and classifier settings.
# - Balance or augment classes if distribution is uneven.
# - For production, wrap the saved pipeline in an API (Flask/FastAPI) and add logging, auth, and monitoring.

# Files overview
# - scripts/collect_data.py — collect articles via RSS or NewsAPI, clean and optionally balance them.
# - scripts/run_demo.py — load data, preprocess, vectorize, train, evaluate, and save model.
# - scripts/streamlit_app.py — interactive app for single and batch predictions.
# - src/preprocess.py — text cleaning and NLTK setup.
# - src/features.py — BoW and TF‑IDF helper functions.
# - src/train_eval.py — training and evaluation helpers.
# - data/ — sample.csv and expanded.csv (if created).
# - models/ — saved pipelines (e.g., tfidf_nb.joblib).

# Need help or next steps?
# - I can add GridSearchCV tuning, confusion matrix visualizations, a Flask/FastAPI endpoint, or export the model to ONNX. Tell me which and I’ll prepare the changes."# News-Article-Categorizer-NLP-Machine-Learning-" 
