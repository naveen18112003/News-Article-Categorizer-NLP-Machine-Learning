from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer


def vectorize_bow(train_texts, test_texts, max_features=5000):
    vect = CountVectorizer(max_features=max_features)
    X_train = vect.fit_transform(train_texts)
    X_test = vect.transform(test_texts)
    return vect, X_train, X_test


def vectorize_tfidf(train_texts, test_texts, max_features=5000):
    vect = TfidfVectorizer(max_features=max_features)
    X_train = vect.fit_transform(train_texts)
    X_test = vect.transform(test_texts)
    return vect, X_train, X_test
