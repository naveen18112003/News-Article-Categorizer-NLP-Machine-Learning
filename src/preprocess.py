import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer


def _ensure_nltk():
    try:
        stopwords.words('english')
        nltk.data.find('corpora/wordnet')
    except Exception:
        nltk.download('stopwords')
        nltk.download('wordnet')
        nltk.download('omw-1.4')


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ''
    text = text.lower()
    text = re.sub(r'<[^>]+>', ' ', text)
    text = re.sub(r'[^a-z0-9\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    sw = set(stopwords.words('english'))
    lem = WordNetLemmatizer()
    words = [lem.lemmatize(w) for w in text.split() if w not in sw]
    return ' '.join(words)


def preprocess_series(series):
    _ensure_nltk()
    return series.fillna('').astype(str).apply(clean_text)
