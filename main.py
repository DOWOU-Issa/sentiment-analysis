"""Analyse de sentiments sur 50 000 critiques IMDb.

    python main.py                       entraîne, évalue et sauvegarde le meilleur modèle
    python main.py --predict "Great!"    prédit le sentiment d'une critique
"""

import argparse

from src import (DataLoader, SentimentAnalyzer, evaluate_model, plot_confusion_matrix,
                 plot_model_comparison, save_results)


def run_pipeline(data_path):
    print("[1/4] Chargement des données")
    loader = DataLoader(data_path)
    loader.load_data()
    X_train, X_test, y_train, y_test = loader.split_data()

    print("\n[2/4] Prétraitement et vectorisation TF-IDF")
    analyzer = SentimentAnalyzer()
    X_train_vec, X_test_vec = analyzer.vectorize(X_train, X_test)
    print(f"  matrice d'entraînement : {X_train_vec.shape}")

    print("\n[3/4] Entraînement des modèles")
    results = analyzer.train(X_train_vec, X_test_vec, y_train, y_test)
    print(f"\n  meilleur modèle : {analyzer.best_model_name}")

    print("\n[4/4] Évaluation et sauvegarde")
    cm = evaluate_model(y_test, results[analyzer.best_model_name]["predictions"])
    plot_confusion_matrix(cm, f"Matrice de confusion - {analyzer.best_model_name}")
    plot_model_comparison(results)
    save_results(results, analyzer.best_model_name, len(X_train), len(X_test))
    analyzer.save()
    print("  modèle enregistré dans models/, figures dans results/")
    return analyzer


def show_prediction(analyzer, text):
    label, proba = analyzer.predict(text)
    print(f"\n« {text} »")
    print(f"  -> {label}  (positive {proba['positive']:.2f} / negative {proba['negative']:.2f})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/IMDB Dataset.csv")
    parser.add_argument("--predict", metavar="TEXTE")
    args = parser.parse_args()

    if args.predict:
        show_prediction(SentimentAnalyzer.load(), args.predict)
    else:
        analyzer = run_pipeline(args.data)
        for review in [
            "This movie was absolutely fantastic! Great acting and amazing plot.",
            "Terrible film, complete waste of time. Bad acting and boring story.",
            "The movie was okay, nothing special but not terrible either.",
        ]:
            show_prediction(analyzer, review)
