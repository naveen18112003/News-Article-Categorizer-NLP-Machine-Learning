from pathlib import Path
import sys
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
import numpy as np

# make src importable
project_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(project_root))

from src.preprocess import preprocess_series
from src.features import vectorize_bow, vectorize_tfidf
from src.train_eval import train_and_eval


def fit_and_save_pipeline(X_train, X_test, y_train, y_test):
    tfidf_pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2), MultinomialNB(alpha=1.0))
    tfidf_pipe.fit(X_train, y_train)
    preds = tfidf_pipe.predict(X_test)
    print("TF-IDF saved pipeline accuracy:", (preds == y_test).mean())
    cm = confusion_matrix(y_test, preds, labels=np.unique(y_test))
    print("Confusion matrix:\n", cm)
    # save pipeline
    Path(project_root / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump(tfidf_pipe, project_root / "models" / "tfidf_nb.joblib")
    print("Saved:", project_root / "models" / "tfidf_nb.joblib")


def main():
    # prefer expanded dataset if present
    data_path = project_root / "data" / "expanded.csv"
    if not data_path.exists():
        data_path = project_root / "data" / "sample.csv"
    if not data_path.exists():
        raise FileNotFoundError(f"No dataset found at {project_root / 'data'} (expected expanded.csv or sample.csv)")

    df = pd.read_csv(data_path)
    df['clean'] = preprocess_series(df['text'])
    X = df['clean']
    y = df['category']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    _, Xb_train, Xb_test = vectorize_bow(X_train, X_test)
    res_bow = train_and_eval(Xb_train, Xb_test, y_train, y_test)

    _, Xt_train, Xt_test = vectorize_tfidf(X_train, X_test)
    res_tfidf = train_and_eval(Xt_train, Xt_test, y_train, y_test)

    print('--- BoW Results ---')
    print(f"Accuracy: {res_bow['accuracy']:.4f}")
    print(res_bow['report'])

    print('--- TF-IDF Results ---')
    print(f"Accuracy: {res_tfidf['accuracy']:.4f}")
    print(res_tfidf['report'])

    fit_and_save_pipeline(X_train, X_test, y_train, y_test)


if __name__ == "__main__":
    main()