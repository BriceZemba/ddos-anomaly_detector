"""
Module de chargement des données CIC-IDS-2017.
Gère la concaténation de multiples fichiers CSV et la validation des données.
"""

import os
import glob
import logging
from typing import List, Optional, Tuple
import pandas as pd
import numpy as np

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class CICIDS2017Loader:
    """
    Chargeur de données pour le dataset CIC-IDS-2017.
    
    Le CIC-IDS-2017 est un dataset réaliste de trafic réseau contenant
    des activités normales et des attaques DDoS, DoS, Brute Force, etc.
    """
    
    def __init__(self, data_path: str):
        """
        Args:
            data_path: Chemin vers le répertoire contenant les fichiers CSV
        """
        self.data_path = data_path
        self.raw_data: Optional[pd.DataFrame] = None
        
    def discover_files(self) -> List[str]:
        """
        Découvre automatiquement les fichiers CSV CIC-IDS-2017.
        
        Returns:
            Liste des chemins de fichiers trouvés
        """
        pattern = os.path.join(self.data_path, "*.csv")
        files = sorted(glob.glob(pattern))
        
        if not files:
            raise FileNotFoundError(
                f"Aucun fichier CSV trouvé dans {self.data_path}. "
                f"Veuillez télécharger CIC-IDS-2017 depuis "
                f"https://www.unb.ca/cic/datasets/ids-2017.html"
            )
        
        logger.info(f"{len(files)} fichiers trouvés: {[os.path.basename(f) for f in files]}")
        return files
    
    def load_single_file(self, filepath: str) -> pd.DataFrame:
        """
        Charge un fichier CSV individuel avec gestion des encodages.
        
        Args:
            filepath: Chemin du fichier
            
        Returns:
            DataFrame pandas
        """
        # Essayer différents encodages car CIC-IDS-2017 peut varier
        encodings = ['utf-8', 'latin-1', 'cp1252', 'iso-8859-1']
        
        for encoding in encodings:
            try:
                df = pd.read_csv(filepath, encoding=encoding)
                logger.info(f"Chargé {os.path.basename(filepath)}: {df.shape}")
                return df
            except UnicodeDecodeError:
                continue
        
        raise ValueError(f"Impossible de décoder {filepath}")
    
    def load_all(self, files: Optional[List[str]] = None) -> pd.DataFrame:
        """
        Charge et concatène tous les fichiers CSV.
        
        Args:
            files: Liste optionnelle de fichiers spécifiques
            
        Returns:
            DataFrame concaténé
        """
        if files is None:
            files = self.discover_files()
        
        dataframes = []
        total_rows = 0
        
        for file in files:
            try:
                df = self.load_single_file(file)
                
                # Vérifier la colonne de labels
                if 'Label' not in df.columns:
                    logger.warning(f"Colonne 'Label' manquante dans {file}")
                
                dataframes.append(df)
                total_rows += len(df)
                
            except Exception as e:
                logger.error(f"Erreur lors du chargement de {file}: {e}")
                continue
        
        if not dataframes:
            raise ValueError("Aucun fichier n'a pu être chargé")
        
        # Concaténation avec ignore_index pour réindexer
        self.raw_data = pd.concat(dataframes, ignore_index=True)
        
        logger.info(f"Concaténation terminée: {self.raw_data.shape}")
        logger.info(f"Distribution des labels:\n{self.raw_data['Label'].value_counts()}")
        
        return self.raw_data
    
    def get_label_statistics(self) -> pd.Series:
        """Retourne les statistiques de distribution des labels."""
        if self.raw_data is None:
            raise ValueError("Données non chargées")
        return self.raw_data['Label'].value_counts()
    
    def get_attack_types(self) -> List[str]:
        """Liste les types d'attaques présents dans le dataset."""
        if self.raw_data is None:
            raise ValueError("Données non chargées")
        
        labels = self.raw_data['Label'].unique()
        attacks = [l for l in labels if l != 'BENIGN']
        return attacks