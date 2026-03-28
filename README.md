# Analyse de sentiments sur critiques de films

## Description
Ce projet implémente un pipeline complet d'analyse de sentiments pour classifier des critiques de films comme positives ou négatives. Il utilise le dataset IMDb de 50 000 critiques.

## Architecture du projet
sentiment-analysis/
├── data/ # Données IMDb
│ └── IMDB Dataset.csv
├── models/ # Modèles sauvegardés
│ ├── best_model.pkl
│ ├── vectorizer.pkl
│ └── preprocessor.pkl
├── notebooks/ # Notebooks d'exploration
├── results/ # Visualisations et résultats
│ ├── confusion_matrix.png
│ ├── final_analysis.png
│ └── model_performance.txt
├── src/ # Code source modulaire
├── main.py # Pipeline principal
└── README.md

## Technologies utilisées
- Python 3.9
- Pandas, NumPy (manipulation des données)
- Scikit-learn (modélisation)
- NLTK (traitement du langage naturel)
- Matplotlib, Seaborn (visualisation)

## Installation

### 1. Cloner le dépôt
```bash
git clone <votre-repo>
cd sentiment-analysis

### 2.Créer l'environnement conda
conda create -n sentiment_analysis python=3.9
conda activate sentiment_analysis

### 3. Installer les dépendances
pip install pandas numpy scikit-learn matplotlib seaborn nltk jupyter

### 4. Télécharger le dataset
Téléchargez IMDB Dataset.csv depuis Kaggle et placez-le dans le dossier data/ :
https://www.kaggle.com/datasets/marawaneslam/movie-reviews-sentiment-analysis-datasetimdb

```markdown
# Sentiment Analysis

Projet de data mining : analyse de sentiments sur des critiques de films IMDb.  
Pipeline complet avec prétraitement, modélisation, évaluation et visualisation.

---

## Utilisation

### Exécuter le pipeline complet
```bash
python main.py
```

### Utiliser le notebook
```bash
jupyter notebook notebooks/sentiment_analysis.ipynb
```

### Prédire une nouvelle critique
```python
import joblib
from main import predict_new_review

predict_new_review("This movie is amazing! I loved it.")
```

---

## Résultats

### Performances des modèles

| Modèle               | Accuracy |
|-----------------------|----------|
| Logistic Regression   | 88.6%    |
| Naive Bayes           | 85.5%    |
| Random Forest         | 84.8%    |

### Matrice de confusion (Logistic Regression)

|                       | Prédit Négatif | Prédit Positif |
|-----------------------|----------------|----------------|
| Réel Négatif          | 4373           | 627            |
| Réel Positif          | 514            | 4486           |

---

## Analyse

- Le modèle Logistic Regression obtient les meilleures performances avec 88.6% d'accuracy.  
- Les critiques très positives ou très négatives sont correctement classifiées avec une probabilité > 0.99.  
- Les critiques mitigées sont plus difficiles à classifier (ex: "The movie was okay").

---

## Pipeline

1. Chargement des données : 50 000 critiques IMDb équilibrées  
2. Prétraitement :
   - Mise en minuscules  
   - Suppression des balises HTML et ponctuation  
   - Suppression des stopwords  
   - Lemmatisation  
3. Vectorisation : TF-IDF avec 5000 features et n-grams (1,2)  
4. Modélisation : comparaison de 3 modèles (Logistic Regression, Naive Bayes, Random Forest)  
5. Évaluation : Accuracy, classification report, matrice de confusion  

---

## Améliorations possibles

- Optimisation des hyperparamètres avec GridSearchCV  
- Test d'autres modèles (SVM, XGBoost)  
- Utilisation d'embeddings (Word2Vec, GloVe)  
- Modèles avancés (LSTM, BERT)  
- Déploiement via API Flask ou Streamlit  

---

## Auteur

Dowou Issa
```