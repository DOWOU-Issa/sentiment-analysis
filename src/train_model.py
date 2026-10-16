"""Vectorisation TF-IDF et comparaison de trois classifieurs."""

import os

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.naive_bayes import MultinomialNB

from .preprocessing import TextPreprocessor


class SentimentAnalyzer:
    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.models = {
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "Naive Bayes": MultinomialNB(),
            "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        }
        self.results = {}
        self.best_model_name = None
        self.best_model = None

    def vectorize(self, X_train, X_test):
        X_train = X_train.apply(self.preprocessor.preprocess)
        X_test = X_test.apply(self.preprocessor.preprocess)
        return self.vectorizer.fit_transform(X_train), self.vectorizer.transform(X_test)

    def train(self, X_train, X_test, y_train, y_test):
        for name, model in self.models.items():
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            self.results[name] = {"accuracy": accuracy_score(y_test, y_pred), "predictions": y_pred}
            print(f"  {name:<20} accuracy = {self.results[name]['accuracy']:.4f}")
        self.best_model_name = max(self.results, key=lambda m: self.results[m]["accuracy"])
        self.best_model = self.models[self.best_model_name]
        return self.results

    def predict(self, text):
        vec = self.vectorizer.transform([self.preprocessor.preprocess(text)])
        label = self.best_model.predict(vec)[0]
        proba = dict(zip(self.best_model.classes_, self.best_model.predict_proba(vec)[0]))
        return label, proba

    def save(self, folder="models"):
        os.makedirs(folder, exist_ok=True)
        joblib.dump(self.best_model, os.path.join(folder, "best_model.pkl"))
        joblib.dump(self.vectorizer, os.path.join(folder, "vectorizer.pkl"))

    @classmethod
    def load(cls, folder="models"):
        analyzer = cls()
        analyzer.best_model = joblib.load(os.path.join(folder, "best_model.pkl"))
        analyzer.vectorizer = joblib.load(os.path.join(folder, "vectorizer.pkl"))
        return analyzer
