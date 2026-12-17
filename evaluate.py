"""Run python evaluate.py [tweets.parquet] to reproduce the held-out metrics.

Dependencies: python -m pip install pandas pyarrow scikit-learn
"""
import sys

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import LinearSVC


def evaluate(source):
    data = pd.read_parquet(source)
    text = (
        data.text.str.lower()
        .str.replace(r"https?://\S+", " url ", regex=True)
        .str.replace(r"@\w+", " user ", regex=True)
        .str.findall(r"\b\w\w+\b")
        .str.join(" ")
    )
    features = data[["airline"]].assign(text=text)
    labels = data.sentiment
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=307)
    train, test = next(splitter.split(features, labels, groups=text))
    assert set(text.iloc[train]).isdisjoint(text.iloc[test])

    vectorizer = ColumnTransformer([
        ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), "text"),
        ("airline", OneHotEncoder(handle_unknown="ignore"), ["airline"]),
    ])
    model = make_pipeline(
        vectorizer,
        LinearSVC(C=0.5, class_weight="balanced", dual="auto", max_iter=10000, random_state=307),
    )
    model.fit(features.iloc[train], labels.iloc[train])
    predicted = model.predict(features.iloc[test])
    print(classification_report(labels.iloc[test], predicted, digits=4))
    print("Rows = actual, columns = predicted (negative, neutral, positive)")
    print(confusion_matrix(labels.iloc[test], predicted))


if __name__ == "__main__":
    dataset = "https://lab.cs307.org/tweets/data/tweets.parquet"
    evaluate(sys.argv[1] if len(sys.argv) > 1 else dataset)
