# Analyse de sentiments sur des critiques de films

Classification de 50 000 critiques IMDb en **positives** ou **négatives** : nettoyage du texte, vectorisation TF-IDF et comparaison de trois modèles.

## Résultats

Jeu de test de 10 000 critiques (80 / 20, stratifié) :

| Modèle | Accuracy |
|---|---|
| **Régression logistique** | **88,5 %** |
| Naive Bayes | 85,2 % |
| Random Forest | 84,9 % |

La régression logistique est retenue. Elle classe sans hésiter les avis très tranchés ; les critiques mitigées (« okay, nothing special ») restent son point faible, car le vocabulaire négatif (« nothing », « not terrible ») y domine.

![Comparaison des modèles](results/model_comparison.png)

## Pipeline

1. **Chargement** : `IMDB Dataset.csv` (colonnes `review`, `sentiment`), 25 000 critiques de chaque classe.
2. **Prétraitement** : minuscules, suppression des balises `<br>`, de la ponctuation et des chiffres, retrait des stopwords anglais, lemmatisation (NLTK).
3. **Vectorisation** : TF-IDF, 5 000 termes, unigrammes et bigrammes.
4. **Modèles** : régression logistique, Naive Bayes multinomial, Random Forest (100 arbres).
5. **Évaluation** : accuracy, rapport de classification, matrice de confusion.

## Structure

```
main.py               pipeline complet et prédiction en ligne de commande
src/
├── data_loader.py    chargement et découpage train / test
├── preprocessing.py  nettoyage et lemmatisation
├── train_model.py    TF-IDF, entraînement, sauvegarde et chargement
├── evaluate.py       rapport de classification, scores
└── visualize.py      matrice de confusion, comparaison des modèles
notebooks/            exploration du jeu de données
data/                 IMDB Dataset.csv (non versionné)
models/, results/     générés par main.py
```

## Lancer le projet

```bash
git clone https://github.com/DOWOU-Issa/sentiment-analysis.git
cd sentiment-analysis
pip install -r requirements.txt
```

Télécharger [IMDB Dataset.csv](https://www.kaggle.com/datasets/lakshmi25npathi/imdb-dataset-of-50k-movie-reviews) et le placer dans `data/`, puis :

```bash
python main.py                                   # entraînement et évaluation (2 à 3 minutes)
python main.py --predict "A beautiful, moving film."
```

## Pistes d'amélioration

- Gérer la négation (« not terrible ») avec des bigrammes dédiés ou un modèle contextuel.
- Optimiser les hyperparamètres (GridSearchCV).
- Comparer avec un Transformer fine-tuné (voir le projet [ag-news-distilbert](https://github.com/DOWOU-Issa/ag-news-distilbert)).

## Auteur

Dowou Issa · [Portfolio](https://dowou-issa.github.io/portfolio-personnel/) · Licence MIT
