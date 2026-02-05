"""
Pipeline de prétraitement pour la détection d'anomalies réseau.
Implémente la séparation BENIGN/ATTACK et la normalisation.
"""

import logging
from typing import Tuple, List, Optional
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CICIDSPreprocessor:
    """
    Préprocesseur pour CIC-IDS-2017.
    
    Stratégie de validation non-supervisée:
    - Entraînement: uniquement trafic BENIGN (normal)
    - Test: BENIGN + ATTACK (évaluation réaliste)
    """
    
    def __init__(
        self,
        drop_columns: List[str],
        scaler_type: str = "StandardScaler",
        test_size: float = 0.3,
        random_state: int = 42
    ):
        self.drop_columns = drop_columns
        self.scaler_type = scaler_type
        self.test_size = test_size
        self.random_state = random_state
        
        self.scaler = None
        self.feature_columns: List[str] = []
        self.label_encoder = LabelEncoder()
        
    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Nettoyage des données: valeurs manquantes et infinies.
        
        Args:
            df: DataFrame brut
            
        Returns:
            DataFrame nettoyé
        """
        initial_shape = df.shape
        logger.info(f"Nettoyage: shape initiale {initial_shape}")
        
        # Suppression des colonnes non désirées (si elles existent)
        cols_to_drop = [col for col in self.drop_columns if col in df.columns]
        df_clean = df.drop(columns=cols_to_drop)
        logger.info(f"Colonnes supprimées: {cols_to_drop}")
        
        # Remplacement des valeurs infinies
        df_clean = df_clean.replace([np.inf, -np.inf], np.nan)
        
        # Suppression des lignes avec valeurs manquantes
        # (stratégie conservatrice pour la fiabilité IDS)
        df_clean = df_clean.dropna()
        
        # Conversion des colonnes numériques (forcer le type float)
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            df_clean[col] = pd.to_numeric(df_clean[col], errors='coerce')
        
        # Suppression des lignes avec NaN après conversion
        df_clean = df_clean.dropna()
        
        final_shape = df_clean.shape
        logger.info(f"Nettoyage: shape finale {final_shape}")
        logger.info(f"Lignes supprimées: {initial_shape[0] - final_shape[0]}")
        
        return df_clean
    
    def encode_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Binarisation des labels:
        - 0: BENIGN (trafic normal)
        - 1: ATTACK (toute anomalie)
        
        Args:
            df: DataFrame avec colonne 'Label'
            
        Returns:
            DataFrame avec labels binaires
        """
        if 'Label' not in df.columns:
            raise ValueError("Colonne 'Label' manquante")
        
        # Binarisation: BENIGN = 0, tout le reste = 1
        df['Label_Binary'] = (df['Label'] != 'BENIGN').astype(int)
        
        # Conservation du label original pour analyse
        df['Label_Original'] = df['Label']
        
        logger.info("Distribution binaire:")
        logger.info(df['Label_Binary'].value_counts())
        
        return df
    
    def prepare_train_test_split(
        self, 
        df: pd.DataFrame
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Séparation entraînement/test pour apprentissage non-supervisé.
        
        Stratégie:
        1. Séparer BENIGN et ATTACK
        2. Split BENIGN en train/val/test_benign
        3. Combiner test_benign avec tous les ATTACK pour le test final
        
        Returns:
            X_train, X_test, y_train, y_test
        """
        # Séparation par classe
        benign_df = df[df['Label_Binary'] == 0].copy()
        attack_df = df[df['Label_Binary'] == 1].copy()
        
        logger.info(f"BENIGN samples: {len(benign_df)}")
        logger.info(f"ATTACK samples: {len(attack_df)}")
        
        # Features (exclure les colonnes de labels)
        exclude_cols = ['Label', 'Label_Binary', 'Label_Original']
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        self.feature_columns = feature_cols
        
        # Split du trafic BENIGN
        benign_train, benign_test = train_test_split(
            benign_df,
            test_size=self.test_size,
            random_state=self.random_state,
            stratify=None  # Pas de stratification (une seule classe)
        )
        
        # Construction des ensembles finaux
        # Entraînement: uniquement BENIGN
        X_train = benign_train[feature_cols].values
        y_train = benign_train['Label_Binary'].values  # Sera tous 0
        
        # Test: BENIGN (portion test) + tous les ATTACK
        test_df = pd.concat([benign_test, attack_df], ignore_index=True)
        X_test = test_df[feature_cols].values
        y_test = test_df['Label_Binary'].values
        
        logger.info(f"Train set: {X_train.shape}, labels: {np.unique(y_train, return_counts=True)}")
        logger.info(f"Test set: {X_test.shape}, labels: {np.unique(y_test, return_counts=True)}")
        
        return X_train, X_test, y_train, y_test
    
    def fit_scaler(self, X_train: np.ndarray) -> None:
        """Fit le scaler sur les données d'entraînement uniquement."""
        if self.scaler_type == "StandardScaler":
            self.scaler = StandardScaler()
        else:
            raise ValueError(f"Scaler {self.scaler_type} non supporté")
        
        self.scaler.fit(X_train)
        logger.info("Scaler entraîné sur données d'entraînement")
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """Transforme les données avec le scaler fitté."""
        if self.scaler is None:
            raise ValueError("Scaler non entraîné. Appeler fit_scaler d'abord.")
        return self.scaler.transform(X)
    
    def fit_transform(self, X_train: np.ndarray) -> np.ndarray:
        """Fit et transforme les données d'entraînement."""
        self.fit_scaler(X_train)
        return self.transform(X_train)
    
    def save_scaler(self, filepath: str) -> None:
        """Sauvegarde le scaler pour déploiement."""
        if self.scaler is None:
            raise ValueError("Aucun scaler à sauvegarder")
        joblib.dump(self.scaler, filepath)
        logger.info(f"Scaler sauvegardé: {filepath}")
    
    def load_scaler(self, filepath: str) -> None:
        """Charge un scaler pré-entraîné."""
        self.scaler = joblib.load(filepath)
        logger.info(f"Scaler chargé: {filepath}")
    
    def get_feature_names(self) -> List[str]:
        """Retourne les noms des features utilisées."""
        return self.feature_columns
    
    def process_pipeline(self, df: pd.DataFrame) -> Tuple[np.ndarray, ...]:
        """
        Pipeline complet de prétraitement.
        
        Args:
            df: DataFrame brut CIC-IDS-2017
            
        Returns:
            X_train_scaled, X_test_scaled, y_train, y_test
        """
        # Nettoyage
        df_clean = self.clean_data(df)
        
        # Encodage des labels
        df_encoded = self.encode_labels(df_clean)
        
        # Séparation train/test
        X_train, X_test, y_train, y_test = self.prepare_train_test_split(df_encoded)
        
        # Normalisation (fit sur train uniquement)
        X_train_scaled = self.fit_transform(X_train)
        X_test_scaled = self.transform(X_test)
        
        logger.info("Pipeline de prétraitement terminé avec succès")
        
        return X_train_scaled, X_test_scaled, y_train, y_test