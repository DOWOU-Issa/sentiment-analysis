"""Rapport de classification et sauvegarde des scores."""

import os

from sklearn.metrics import classification_report, confusion_matrix


def evaluate_model(y_test, y_pred, labels=("negative", "positive")):
    print(classification_report(y_test, y_pred, digits=3))
    return confusion_matrix(y_test, y_pred, labels=list(labels))


def save_results(results, best_name, n_train, n_test, path="results/model_performance.txt"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("Analyse de sentiments - critiques IMDb\n\n")
        f.write(f"Entraînement / test : {n_train} / {n_test}\n")
        f.write(f"Meilleur modèle : {best_name}\n\n")
        for name, r in results.items():
            f.write(f"{name:<20} {r['accuracy']:.4f}\n")
