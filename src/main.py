"""
Pipeline principal d'entraînement et d'évaluation.
Point d'entrée pour la reproduction des résultats.
"""

import os
import sys
import logging
import json
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt

# Imports locaux
from data_loader import CICIDS2017Loader
from preprocessing import CICIDSPreprocessor
from models.isolation_forest import IDSIsolationForest
from models.lstm_model import IDSLSTM

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class DDoSDetectionPipeline:
    """
    Pipeline complet de détection DDoS.
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        self.data_loader: CICIDS2017Loader = None
        self.preprocessor: CICIDSPreprocessor = None
        self.models = {}
        self.results = {}
        
        # Créer les répertoires
        Path("results/figures").mkdir(parents=True, exist_ok=True)
        Path("models/saved").mkdir(parents=True, exist_ok=True)
        
    def load_data(self) -> pd.DataFrame:
        """Charge les données CIC-IDS-2017."""
        logger.info("=" * 50)
        logger.info("ÉTAPE 1: Chargement des données")
        logger.info("=" * 50)
        
        self.data_loader = CICIDS2017Loader(self.config['dataset']['path'])
        df = self.data_loader.load_all()
        
        # Statistiques
        stats = self.data_loader.get_label_statistics()
        logger.info(f"\nStatistiques du dataset:\n{stats}")
        
        attacks = self.data_loader.get_attack_types()
        logger.info(f"\nTypes d'attaques détectés: {attacks}")
        
        return df
    
    def preprocess(self, df: pd.DataFrame) -> tuple:
        """Prétraite les données."""
        logger.info("\n" + "=" * 50)
        logger.info("ÉTAPE 2: Prétraitement")
        logger.info("=" * 50)
        
        self.preprocessor = CICIDSPreprocessor(
            drop_columns=self.config['preprocessing']['drop_columns'],
            test_size=self.config['training']['test_size'],
            random_state=self.config['training']['random_state']
        )
        
        X_train, X_test, y_train, y_test = self.preprocessor.process_pipeline(df)
        
        # Sauvegarde du scaler
        self.preprocessor.save_scaler("models/saved/scaler.joblib")
        
        logger.info(f"\nFeatures utilisées ({len(self.preprocessor.get_feature_names())}):")
        logger.info(self.preprocessor.get_feature_names()[:10])  # Premier 10
        
        return X_train, X_test, y_train, y_test
    
    def train_isolation_forest(self, X_train: np.ndarray) -> IDSIsolationForest:
        """Entraîne Isolation Forest."""
        logger.info("\n" + "=" * 50)
        logger.info("ÉTAPE 3: Entraînement Isolation Forest")
        logger.info("=" * 50)
        
        if_config = self.config['modeling']['isolation_forest']
        
        model = IDSIsolationForest(**if_config)
        model.fit(X_train)
        
        self.models['isolation_forest'] = model
        model.save_model("models/saved/isolation_forest.joblib")
        
        return model
    
    def train_lstm(self, X_train: np.ndarray) -> IDSLSTM:
        """Entraîne LSTM."""
        logger.info("\n" + "=" * 50)
        logger.info("ÉTAPE 4: Entraînement LSTM")
        logger.info("=" * 50)
        
        lstm_config = self.config['modeling']['lstm']
        
        model = IDSLSTM(
            input_size=X_train.shape[1],
            **lstm_config,
            device="cpu"
        )
        
        # Entraînement avec validation interne
        history = model.fit(X_train)
        
        self.models['lstm'] = model
        model.save_model("models/saved/lstm.pth")
        
        # Plot courbe d'entraînement
        plt.figure(figsize=(10, 6))
        plt.plot(history['train_loss'], label='Train Loss')
        if history['val_loss']:
            plt.plot(history['val_loss'], label='Val Loss')
        plt.xlabel('Epoch')
        plt.ylabel('MSE Loss')
        plt.title('Courbe d\'entraînement LSTM')
        plt.legend()
        plt.savefig("results/figures/lstm_training.png", dpi=300)
        plt.close()
        
        return model
    
    def evaluate_models(
        self, 
        X_test: np.ndarray, 
        y_test: np.ndarray
    ) -> Dict[str, Dict]:
        """Évalue tous les modèles."""
        logger.info("\n" + "=" * 50)
        logger.info("ÉTAPE 5: Évaluation")
        logger.info("=" * 50)
        
        comparison_results = {}
        
        # Évaluation Isolation Forest
        if 'isolation_forest' in self.models:
            logger.info("\n--- Évaluation Isolation Forest ---")
            if_model = self.models['isolation_forest']
            if_metrics = if_model.evaluate(X_test, y_test)
            
            # Scores pour visualisation
            if_scores = if_model.anomaly_score(X_test)
            if_pred = if_model.predict(X_test)
            
            # Rapport complet
            evaluator = IDSEvaluator("Isolation Forest")
            if_report = evaluator.generate_report(
                y_test, if_pred, if_scores,
                save_dir="results/figures"
            )
            
            comparison_results['Isolation Forest'] = if_metrics
            self.results['isolation_forest'] = if_metrics
        
        # Évaluation LSTM
        if 'lstm' in self.models:
            logger.info("\n--- Évaluation LSTM ---")
            lstm_model = self.models['lstm']
            lstm_metrics, y_seq, y_pred, scores = lstm_model.evaluate(X_test, y_test)
            
            # Rapport complet
            evaluator = IDSEvaluator("LSTM")
            lstm_report = evaluator.generate_report(
                y_seq, y_pred, scores,
                save_dir="results/figures"
            )
            
            comparison_results['LSTM'] = lstm_metrics
            self.results['lstm'] = lstm_metrics
        
        # Comparaison finale
        logger.info("\n" + "=" * 50)
        logger.info("COMPARAISON FINALE")
        logger.info("=" * 50)
        
        evaluator = IDSEvaluator("Comparaison")
        df_comparison = evaluator.compare_models(
            comparison_results,
            save_path="results/figures/comparison.png"
        )
        
        # Sauvegarde JSON des résultats
        with open("results/metrics.json", 'w') as f:
            json.dump(self.results, f, indent=2)
        
        # Tableau LaTeX pour article
        latex_table = df_comparison.to_latex(float_format="%.4f")
        with open("results/comparison_table.tex", 'w') as f:
            f.write(latex_table)
        
        return self.results
    
    def run_full_pipeline(self):
        """Exécute le pipeline complet."""
        try:
            # 1. Chargement
            df = self.load_data()
            
            # 2. Prétraitement
            X_train, X_test, y_train, y_test = self.preprocess(df)
            
            # 3. Entraînement modèles
            self.train_isolation_forest(X_train)
            self.train_lstm(X_train)
            
            # 4. Évaluation
            results = self.evaluate_models(X_test, y_test)
            
            logger.info("\n" + "=" * 50)
            logger.info("PIPELINE TERMINÉ AVEC SUCCÈS")
            logger.info("=" * 50)
            logger.info("Résultats sauvegardés dans results/")
            logger.info("Modèles sauvegardés dans models/saved/")
            
            return results
            
        except Exception as e:
            logger.error(f"Erreur dans le pipeline: {e}", exc_info=True)
            raise


def main():
    parser = argparse.ArgumentParser(description='Pipeline DDoS Detection')
    parser.add_argument('--config', default='config.yaml', help='Chemin config')
    parser.add_argument('--skip-training', action='store_true', help='Skip entraînement')
    parser.add_argument('--evaluate-only', action='store_true', help='Évaluation uniquement')
    args = parser.parse_args()
    
    pipeline = DDoSDetectionPipeline(args.config)
    pipeline.run_full_pipeline()


if __name__ == "__main__":
    main()