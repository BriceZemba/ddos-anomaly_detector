"""
Implémentation de Isolation Forest pour la détection d'anomalies réseau.
Baseline non-supervisée efficace pour les données tabulaires.
"""

import logging
from typing import Optional, Dict, Any
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
import joblib

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class IDSIsolationForest:
    """
    Wrapper Isolation Forest pour la détection d'intrusion.
    
    Justification méthodologique:
    - Isolation Forest excelle dans la détection d'anomalies isolées
    - Complexité O(t n log ψ) où t=n_trees, n=sample_size, ψ=subsample_size
    - Adapté aux données réseau à haute dimensionnalité
    - Ne nécessite pas de labels pour l'entraînement (parfait pour IDS)
    """
    
    def __init__(
        self,
        n_estimators: int = 100,
        contamination: str = "auto",
        max_samples: str = "auto",
        random_state: int = 42,
        n_jobs: int = -1,
        **kwargs
    ):
        """
        Args:
            n_estimators: Nombre d'arbres (100-200 recommandé)
            contamination: Proportion attendue d'anomalies ("auto" ou float)
            max_samples: Taille des sous-échantillons pour chaque arbre
        """
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            max_samples=max_samples,
            random_state=random_state,
            n_jobs=n_jobs,
            **kwargs
        )
        
        self.threshold: Optional[float] = None
        self.is_fitted = False
        
    def fit(self, X_train: np.ndarray) -> 'IDSIsolationForest':
        """
        Entraînement non-supervisé sur trafic BENIGN uniquement.
        
        Args:
            X_train: Données d'entraînement (normales uniquement)
        """
        logger.info(f"Entraînement Isolation Forest sur {X_train.shape}")
        self.model.fit(X_train)
        self.is_fitted = True
        
        # Calcul du seuil basé sur les scores d'entraînement
        train_scores = self.decision_function(X_train)
        # Le seuil est le minimum des scores d'entraînement (trafic normal)
        self.threshold = np.min(train_scores)
        logger.info(f"Seuil calculé: {self.threshold:.4f}")
        
        return self
    
    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """
        Retourne le score d'anomalie (plus négatif = plus anormal).
        
        Args:
            X: Données à scorer
            
        Returns:
            Scores d'anomalie (négatifs pour anomalies)
        """
        if not self.is_fitted:
            raise ValueError("Modèle non entraîné")
        return self.model.decision_function(X)
    
    def anomaly_score(self, X: np.ndarray) -> np.ndarray:
        """
        Scores normalisés [0, 1] où 1 = très anormal.
        
        Transformation: -decision_function pour obtenir des scores positifs
        pour les anomalies, puis normalisation min-max.
        """
        raw_scores = -self.decision_function(X)
        # Normalisation min-max sur [0, 1]
        return (raw_scores - raw_scores.min()) / (raw_scores.max() - raw_scores.min() + 1e-10)
    
    def predict(self, X: np.ndarray, threshold: Optional[float] = None) -> np.ndarray:
        """
        Prédiction binaire: 1 = anomalie, 0 = normal.
        
        Args:
            X: Données
            threshold: Seuil optionnel (sinon utilise self.threshold)
            
        Returns:
            Prédictions binaires
        """
        if threshold is None:
            threshold = self.threshold
        
        scores = self.decision_function(X)
        # Isolation Forest: scores négatifs = anomalies
        return (scores < threshold).astype(int)
    
    def evaluate(self, X_test: np.ndarray, y_true: np.ndarray) -> Dict[str, float]:
        """
        Évaluation complète avec métriques IDS standards.
        
        Args:
            X_test: Données de test
            y_true: Labels binaires (0=normal, 1=attaque)
            
        Returns:
            Dictionnaire des métriques
        """
        # Scores continus pour ROC-AUC
        anomaly_scores = self.anomaly_score(X_test)
        
        # Prédiction binaire avec seuil optimal
        y_pred = self.predict(X_test)
        
        # Métriques
        metrics = {
            'roc_auc': roc_auc_score(y_true, anomaly_scores),
            'f1_score': f1_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'fpr': self._calculate_fpr(y_true, y_pred),
            'threshold_used': self.threshold
        }
        
        logger.info("=== Résultats Isolation Forest ===")
        for metric, value in metrics.items():
            if isinstance(value, float):
                logger.info(f"{metric}: {value:.4f}")
        
        return metrics
    
    def _calculate_fpr(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calcule le False Positive Rate."""
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        return fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    def find_optimal_threshold(
        self, 
        X_val: np.ndarray, 
        y_val: np.ndarray,
        metric: str = 'f1'
    ) -> float:
        """
        Recherche du seuil optimal sur validation set.
        
        Args:
            X_val: Données de validation
            y_val: Labels de validation
            metric: Métrique à optimiser ('f1', 'youden')
            
        Returns:
            Seuil optimal
        """
        from sklearn.metrics import roc_curve
        
        scores = self.anomaly_score(X_val)
        
        if metric == 'f1':
            # Grid search sur les percentiles
            best_f1 = 0
            best_thresh = 0.5
            
            for percentile in range(50, 99):
                thresh = np.percentile(scores, percentile)
                y_pred = (scores > thresh).astype(int)
                f1 = f1_score(y_val, y_pred)
                
                if f1 > best_f1:
                    best_f1 = f1
                    best_thresh = thresh
            
            self.threshold = best_thresh
            logger.info(f"Seuil optimal (F1): {best_thresh:.4f}, F1={best_f1:.4f}")
            
        elif metric == 'youden':
            # Index de Youden (sensibilité + spécificité - 1)
            fpr, tpr, thresholds = roc_curve(y_val, scores)
            youden_index = tpr - fpr
            optimal_idx = np.argmax(youden_index)
            self.threshold = thresholds[optimal_idx]
            logger.info(f"Seuil optimal (Youden): {self.threshold:.4f}")
        
        return self.threshold
    
    def save_model(self, filepath: str) -> None:
        """Sauvegarde du modèle."""
        joblib.dump({
            'model': self.model,
            'threshold': self.threshold,
            'is_fitted': self.is_fitted
        }, filepath)
        logger.info(f"Modèle sauvegardé: {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Chargement du modèle."""
        data = joblib.load(filepath)
        self.model = data['model']
        self.threshold = data['threshold']
        self.is_fitted = data['is_fitted']
        logger.info(f"Modèle chargé: {filepath}")