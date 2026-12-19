"""Importable scikit-learn pipeline helpers and LabelEncoder wrapper for XGBoost."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.preprocessing import LabelEncoder

from app.ml.preprocessing import clean_ticket_text


def build_tfidf_union() -> FeatureUnion:
    """Build combined word (1-2) and character-wb (3-5) TF-IDF feature extractor."""
    return FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    preprocessor=clean_ticket_text,
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=8000,
                    sublinear_tf=True,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    preprocessor=clean_ticket_text,
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    max_features=10000,
                    sublinear_tf=True,
                ),
            ),
        ]
    )


class StringLabelXGBClassifier(BaseEstimator, ClassifierMixin):
    """Wrap XGBClassifier with LabelEncoder so string class labels serialize cleanly."""

    def __init__(
        self,
        n_estimators: int = 150,
        max_depth: int = 5,
        learning_rate: float = 0.15,
        random_state: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state

    def fit(self, X, y):  # noqa: N803
        from xgboost import XGBClassifier

        self._encoder = LabelEncoder()
        y_encoded = self._encoder.fit_transform(y)
        self.classes_ = self._encoder.classes_
        self._model = XGBClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            learning_rate=self.learning_rate,
            eval_metric="mlogloss",
            random_state=self.random_state,
            n_jobs=2,
        )
        self._model.fit(X, y_encoded)
        return self

    def predict(self, X):  # noqa: N803
        preds = self._model.predict(X)
        return self._encoder.inverse_transform(np.asarray(preds, dtype=int))

    def predict_proba(self, X):  # noqa: N803
        return self._model.predict_proba(X)
