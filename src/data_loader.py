import pandas as pd
import os
from sklearn.model_selection import train_test_split

class DataLoader:
    """
    Classe pour charger et préparer les données IMDb
    """
    
    def __init__(self, data_path='data/IMDB Dataset.csv'):
        """
        Initialise le DataLoader
        
        Parameters:
        data_path (str): Chemin vers le fichier CSV
        """
        self.data_path = data_path
        self.df = None
        
    def load_data(self):
        """
        Charge les données depuis le fichier CSV
        
        Returns:
        pandas.DataFrame: DataFrame contenant les critiques et sentiments
        """
        if not os.path.exists(self.data_path):
            raise FileNotFoundError(f"Fichier non trouvé: {self.data_path}")
        
        self.df = pd.read_csv(self.data_path)
        print(f"Données chargées: {len(self.df)} critiques")
        print(f"Colonnes: {self.df.columns.tolist()}")
        
        return self.df
    
    def get_info(self):
        """
        Affiche les informations sur le dataset
        """
        if self.df is None:
            print("Chargez d'abord les données avec load_data()")
            return
        
        print("=== Informations sur le dataset ===")
        print(f"Nombre total de critiques: {len(self.df)}")
        
        # Distribution des sentiments
        sentiment_counts = self.df['sentiment'].value_counts()
        print(f"\nDistribution des sentiments:")
        for sentiment, count in sentiment_counts.items():
            print(f"  {sentiment}: {count} ({count/len(self.df)*100:.1f}%)")
        
        # Longueur des critiques
        self.df['review_length'] = self.df['review'].str.len()
        print(f"\nLongueur des critiques:")
        print(f"  Moyenne: {self.df['review_length'].mean():.0f} caractères")
        print(f"  Minimum: {self.df['review_length'].min()} caractères")
        print(f"  Maximum: {self.df['review_length'].max()} caractères")
        
        # Valeurs manquantes
        missing = self.df.isnull().sum()
        if missing.sum() > 0:
            print(f"\nValeurs manquantes:")
            print(missing[missing > 0])
    
    def split_data(self, test_size=0.2, random_state=42):
        """
        Divise les données en ensembles d'entraînement et de testP
        
        Parameters:
        test_size (float): Proportion des données pour le test
        random_state (int): Graine aléatoire pour la reproductibilité
        
        Returns:
        tuple: (X_train, X_test, y_train, y_test)
        """
        if self.df is None:
            raise ValueError("Chargez d'abord les données avec load_data()")
        
        X = self.df['review']
        y = self.df['sentiment']
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y  # Garde la même proportion de classes
        )
        
        print(f"\nDivision des données:")
        print(f"  Entraînement: {len(X_train)} critiques")
        print(f"  Test: {len(X_test)} critiques")
        print(f"  Proportion train/test: {len(X_train)/len(X):.1f}/{len(X_test)/len(X):.1f}")
        
        return X_train, X_test, y_train, y_test

if __name__ == "__main__":
    # Test de la classe DataLoader
    loader = DataLoader()
    df = loader.load_data()
    loader.get_info()
    X_train, X_test, y_train, y_test = loader.split_data()