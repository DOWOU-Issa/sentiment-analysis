"""
Analyse de sentiments sur des critiques de films
Pipeline complet : chargement, prétraitement, entraînement, évaluation
"""

import os
import sys
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import re
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Télécharger les ressources NLTK
nltk.download('stopwords', quiet=True)
nltk.download('wordnet', quiet=True)
nltk.download('punkt', quiet=True)


class TextPreprocessor:
    """Prétraitement du texte pour l'analyse de sentiments"""
    
    def __init__(self):
        self.stop_words = set(stopwords.words('english'))
        self.lemmatizer = WordNetLemmatizer()
    
    def clean_text(self, text):
        """Nettoyage de base du texte"""
        text = text.lower()
        text = re.sub(r'<br\s*/?>', ' ', text)
        text = text.translate(str.maketrans('', '', string.punctuation))
        text = re.sub(r'\d+', '', text)
        text = ' '.join(text.split())
        return text
    
    def preprocess(self, text):
        """Pipeline complet de prétraitement"""
        text = self.clean_text(text)
        tokens = nltk.word_tokenize(text)
        tokens = [t for t in tokens if t not in self.stop_words]
        tokens = [self.lemmatizer.lemmatize(t) for t in tokens]
        return ' '.join(tokens)


class SentimentAnalyzer:
    """Analyseur de sentiments complet"""
    
    def __init__(self, data_path='data/IMDB Dataset.csv'):
        self.data_path = data_path
        self.df = None
        self.preprocessor = TextPreprocessor()
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words='english')
        self.models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Naive Bayes': MultinomialNB(),
            'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        }
        self.best_model = None
        self.best_model_name = None
        self.results = {}
    
    def load_data(self):
        """Chargement des données"""
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Fichier non trouvé: {self.data_path}")
        
        self.df = pd.read_csv(self.data_path)
        print(f"Données chargées: {len(self.df)} critiques")
        print(f"Distribution: {self.df['sentiment'].value_counts().to_dict()}")
        return self.df
    
    def split_data(self, test_size=0.2, random_state=42):
        """Division en ensembles train/test"""
        X = self.df['review']
        y = self.df['sentiment']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Train: {len(X_train)} critiques")
        print(f"Test: {len(X_test)} critiques")
        
        return X_train, X_test, y_train, y_test
    
    def preprocess_data(self, X_train, X_test):
        """Prétraitement et vectorisation"""
        print("Prétraitement des données...")
        
        X_train_processed = X_train.apply(self.preprocessor.preprocess)
        X_test_processed = X_test.apply(self.preprocessor.preprocess)
        
        print("Vectorisation...")
        X_train_vectorized = self.vectorizer.fit_transform(X_train_processed)
        X_test_vectorized = self.vectorizer.transform(X_test_processed)
        
        print(f"Dimensions: {X_train_vectorized.shape}")
        
        return X_train_vectorized, X_test_vectorized
    
    def train_models(self, X_train, X_test, y_train, y_test):
        """Entraînement et évaluation des modèles"""
        print("\n" + "="*60)
        print("ENTRAÎNEMENT DES MODÈLES")
        print("="*60)
        
        for name, model in self.models.items():
            print(f"\nEntraînement de {name}...")
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            
            self.results[name] = {
                'model': model,
                'accuracy': accuracy,
                'predictions': y_pred
            }
            
            print(f"Accuracy: {accuracy:.4f}")
        
        # Identifier le meilleur modèle
        self.best_model_name = max(self.results, key=lambda x: self.results[x]['accuracy'])
        self.best_model = self.results[self.best_model_name]['model']
        
        print(f"\nMeilleur modèle: {self.best_model_name} avec accuracy {self.results[self.best_model_name]['accuracy']:.4f}")
        
        return self.results
    
    def evaluate(self, y_test):
        """Évaluation détaillée du meilleur modèle"""
        print("\n" + "="*60)
        print("ÉVALUATION DU MODÈLE")
        print("="*60)
        
        y_pred = self.results[self.best_model_name]['predictions']
        
        print(f"\nClassification Report - {self.best_model_name}:")
        print(classification_report(y_test, y_pred))
        
        # Matrice de confusion
        cm = confusion_matrix(y_test, y_pred)
        plt.figure(figsize=(6, 5))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
        plt.title(f'Matrice de confusion - {self.best_model_name}')
        plt.ylabel('Réel')
        plt.xlabel('Prédit')
        plt.tight_layout()
        plt.savefig('results/confusion_matrix.png')
        plt.show()
        
        return cm
    
    def save_models(self):
        """Sauvegarde des modèles"""
        os.makedirs('models', exist_ok=True)
        
        joblib.dump(self.best_model, 'models/best_model.pkl')
        joblib.dump(self.vectorizer, 'models/vectorizer.pkl')
        joblib.dump(self.preprocessor, 'models/preprocessor.pkl')
        
        print("\nModèles sauvegardés:")
        print("  - models/best_model.pkl")
        print("  - models/vectorizer.pkl")
        print("  - models/preprocessor.pkl")
    
    def save_results(self):
        """Sauvegarde des résultats"""
        os.makedirs('results', exist_ok=True)
        
        with open('results/model_performance.txt', 'w') as f:
            f.write("=== RÉSULTATS DE L'ANALYSE DE SENTIMENTS ===\n\n")
            f.write(f"Dataset: 50 000 critiques IMDb\n")
            f.write(f"Train/Test: 40 000 / 10 000\n\n")
            f.write(f"Meilleur modèle: {self.best_model_name}\n")
            f.write(f"Accuracy: {self.results[self.best_model_name]['accuracy']:.4f}\n\n")
            f.write("Comparaison des modèles:\n")
            for name, result in self.results.items():
                f.write(f"  {name}: {result['accuracy']:.4f}\n")
        
        print("\nRésultats sauvegardés dans results/model_performance.txt")
    
    def predict(self, review_text):
        """Prédiction sur une nouvelle critique"""
        cleaned = self.preprocessor.preprocess(review_text)
        vectorized = self.vectorizer.transform([cleaned])
        prediction = self.best_model.predict(vectorized)[0]
        probabilities = self.best_model.predict_proba(vectorized)[0]
        
        return prediction, probabilities[1], probabilities[0]
    
    def run_pipeline(self):
        """Exécution du pipeline complet"""
        print("="*60)
        print("ANALYSE DE SENTIMENTS SUR CRITIQUES DE FILMS")
        print("="*60)
        
        # 1. Chargement
        print("\n[1/5] Chargement des données...")
        self.load_data()
        
        # 2. Division
        print("\n[2/5] Division des données...")
        X_train, X_test, y_train, y_test = self.split_data()
        
        # 3. Prétraitement
        print("\n[3/5] Prétraitement et vectorisation...")
        X_train_vec, X_test_vec = self.preprocess_data(X_train, X_test)
        
        # 4. Entraînement
        print("\n[4/5] Entraînement des modèles...")
        self.train_models(X_train_vec, X_test_vec, y_train, y_test)
        
        # 5. Évaluation
        print("\n[5/5] Évaluation et sauvegarde...")
        self.evaluate(y_test)
        self.save_models()
        self.save_results()
        
        print("\n" + "="*60)
        print("PIPELINE TERMINÉ AVEC SUCCÈS")
        print("="*60)


def predict_new_review(review_text):
    """Fonction utilitaire pour prédire une nouvelle critique"""
    analyzer = SentimentAnalyzer()
    
    # Charger les modèles sauvegardés
    analyzer.best_model = joblib.load('models/best_model.pkl')
    analyzer.vectorizer = joblib.load('models/vectorizer.pkl')
    analyzer.preprocessor = joblib.load('models/preprocessor.pkl')
    
    sentiment, prob_pos, prob_neg = analyzer.predict(review_text)
    
    print(f"\nCritique: {review_text}")
    print(f"Sentiment: {sentiment.upper()}")
    print(f"Probabilité positive: {prob_pos:.3f}")
    print(f"Probabilité négative: {prob_neg:.3f}")
    
    return sentiment, prob_pos, prob_neg


if __name__ == "__main__":
    # Exécuter le pipeline complet
    analyzer = SentimentAnalyzer()
    analyzer.run_pipeline()
    
    # Test avec des exemples
    print("\n" + "="*60)
    print("TEST SUR DE NOUVELLES CRITIQUES")
    print("="*60)
    
    test_reviews = [
        "This movie was absolutely fantastic! Great acting and amazing plot.",
        "Terrible film, complete waste of time. Bad acting and boring story.",
        "The movie was okay, nothing special but not terrible either."
    ]
    
    for review in test_reviews:
        predict_new_review(review)