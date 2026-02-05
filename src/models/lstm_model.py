"""
Implémentation LSTM pour la détection d'anomalies séquentielle.
Modélise le trafic réseau comme une série temporelle multivariée.
"""

import logging
from typing import Tuple, Optional, List, Dict
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class LSTMAutoencoder(nn.Module):
    """
    Autoencodeur LSTM pour la détection d'anomalies.
    
    Architecture:
    - Encoder: LSTM多层压缩 la séquence en vecteur latent
    - Decoder: LSTM reconstruct la séquence à partir du latent
    - Anomalie = erreur de reconstruction élevée
    
    Intuition: Le trafic normal suit des patterns prévisibles;
    les attaques perturbent ces patterns et génèrent des erreurs
    de reconstruction élevées.
    """
    
    def __init__(
        self,
        input_size: int,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        sequence_length: int = 10,
        bidirectional: bool = False
    ):
        super(LSTMAutoencoder, self).__init__()
        
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.sequence_length = sequence_length
        self.bidirectional = bidirectional
        
        # Multiplicateur pour hidden si bidirectionnel
        self.hidden_factor = 2 if bidirectional else 1
        
        # Encoder
        self.encoder_lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=bidirectional
        )
        
        # Decoder (reconstruction)
        self.decoder_lstm = nn.LSTM(
            input_size=hidden_size * self.hidden_factor,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=False  # Decoder toujours unidirectionnel
        )
        
        # Projection finale pour reconstruction
        self.output_layer = nn.Linear(hidden_size, input_size)
        
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode une séquence en vecteur latent.
        
        Args:
            x: (batch, seq_len, input_size)
            
        Returns:
            hidden_state, cell_state du dernier timestep
        """
        _, (hidden, cell) = self.encoder_lstm(x)
        
        # Concaténer les directions si bidirectionnel
        if self.bidirectional:
            # hidden: (num_layers * 2, batch, hidden_size)
            hidden = hidden.view(self.num_layers, 2, -1, self.hidden_size)
            hidden = torch.cat([hidden[:, 0], hidden[:, 1]], dim=-1)
            
            cell = cell.view(self.num_layers, 2, -1, self.hidden_size)
            cell = torch.cat([cell[:, 0], cell[:, 1]], dim=-1)
        
        return hidden, cell
    
    def decode(
        self, 
        hidden: torch.Tensor, 
        cell: torch.Tensor,
        seq_len: int
    ) -> torch.Tensor:
        """
        Décode le vecteur latent en séquence.
        
        Args:
            hidden: (num_layers, batch, hidden_size)
            cell: (num_layers, batch, hidden_size)
            seq_len: Longueur de séquence à reconstruire
            
        Returns:
            Séquence reconstruite (batch, seq_len, input_size)
        """
        batch_size = hidden.size(1)
        
        # Initial input: vecteur nul ou dernier hidden
        decoder_input = torch.zeros(batch_size, 1, self.hidden_size * self.hidden_factor)
        if next(self.parameters()).is_cuda:
            decoder_input = decoder_input.cuda()
        
        outputs = []
        
        for t in range(seq_len):
            # LSTM step
            out, (hidden, cell) = self.decoder_lstm(decoder_input, (hidden, cell))
            
            # Projection
            reconstructed = self.output_layer(out)  # (batch, 1, input_size)
            outputs.append(reconstructed)
            
            # Teacher forcing: utiliser la prédiction comme prochain input
            # (sauf si on veut du teacher forcing avec les vraies données)
            decoder_input = hidden.permute(1, 0, 2)  # reshape pour LSTM
        
        return torch.cat(outputs, dim=1)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass: encode puis décode.
        
        Args:
            x: (batch, seq_len, input_size)
            
        Returns:
            Reconstruction (batch, seq_len, input_size)
        """
        hidden, cell = self.encode(x)
        reconstructed = self.decode(hidden, cell, x.size(1))
        return reconstructed


class SequenceDataset(Dataset):
    """Dataset pour séquences temporelles."""
    
    def __init__(self, sequences: np.ndarray, labels: Optional[np.ndarray] = None):
        self.sequences = torch.FloatTensor(sequences)
        self.labels = torch.LongTensor(labels) if labels is not None else None
        
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        if self.labels is not None:
            return self.sequences[idx], self.labels[idx]
        return self.sequences[idx], None


class IDSLSTM:
    """
    Wrapper pour l'entraînement et l'évaluation du LSTM.
    """
    
    def __init__(
        self,
        input_size: int,
        sequence_length: int = 10,
        hidden_size: int = 128,
        num_layers: int = 2,
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        batch_size: int = 256,
        epochs: int = 50,
        patience: int = 10,
        device: str = "cpu"
    ):
        self.sequence_length = sequence_length
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.device = torch.device(device)
        
        # Modèle
        self.model = LSTMAutoencoder(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
            sequence_length=sequence_length
        ).to(self.device)
        
        # Optimiseur et loss
        self.criterion = nn.MSELoss(reduction='none')  # None pour avoir par élément
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), 
            lr=learning_rate,
            weight_decay=1e-5
        )
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=5
        )
        
        self.reconstruction_errors: Optional[np.ndarray] = None
        self.threshold: Optional[float] = None
        self.training_losses: List[float] = []
        
    def create_sequences(
        self, 
        X: np.ndarray, 
        y: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """
        Crée des séquences temporelles glissantes.
        
        Args:
            X: Données (n_samples, n_features)
            y: Labels optionnels
            
        Returns:
            Séquences (n_sequences, seq_len, n_features), labels séquences
        """
        n_samples = len(X)
        if n_samples < self.sequence_length:
            raise ValueError(f"Pas assez d'échantillons ({n_samples}) pour seq_len={self.sequence_length}")
        
        sequences = []
        sequence_labels = []
        
        for i in range(n_samples - self.sequence_length + 1):
            seq = X[i:i + self.sequence_length]
            sequences.append(seq)
            
            if y is not None:
                # Label = 1 si au moins un ATTACK dans la séquence
                seq_label = int(np.any(y[i:i + self.sequence_length] == 1))
                sequence_labels.append(seq_label)
        
        X_seq = np.array(sequences)
        y_seq = np.array(sequence_labels) if y is not None else None
        
        logger.info(f"Séquences créées: {X_seq.shape}")
        return X_seq, y_seq
    
    def train_epoch(self, dataloader: DataLoader) -> float:
        """Entraîne une époque."""
        self.model.train()
        total_loss = 0
        
        for batch_X, _ in dataloader:
            batch_X = batch_X.to(self.device)
            
            # Forward
            reconstructed = self.model(batch_X)
            
            # Loss: MSE entre input et reconstruction
            loss = self.criterion(reconstructed, batch_X).mean()
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping pour stabilité
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
        
        return total_loss / len(dataloader)
    
    def validate(self, dataloader: DataLoader) -> float:
        """Validation."""
        self.model.eval()
        total_loss = 0
        
        with torch.no_grad():
            for batch_X, _ in dataloader:
                batch_X = batch_X.to(self.device)
                reconstructed = self.model(batch_X)
                loss = self.criterion(reconstructed, batch_X).mean()
                total_loss += loss.item()
        
        return total_loss / len(dataloader)
    
    def fit(
        self, 
        X_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        val_split: float = 0.1
    ) -> Dict[str, List[float]]:
        """
        Entraînement non-supervisé sur séquences BENIGN.
        
        Args:
            X_train: Données d'entraînement
            X_val: Données de validation optionnelles
            val_split: Fraction pour validation si X_val non fourni
            
        Returns:
            Historique d'entraînement
        """
        # Créer séquences
        X_seq, _ = self.create_sequences(X_train)
        
        # Split train/val si nécessaire
        if X_val is None and val_split > 0:
            split_idx = int(len(X_seq) * (1 - val_split))
            X_train_seq = X_seq[:split_idx]
            X_val_seq = X_seq[split_idx:]
        else:
            X_train_seq = X_seq
            X_val_seq, _ = self.create_sequences(X_val) if X_val is not None else (None, None)
        
        # DataLoaders
        train_dataset = SequenceDataset(X_train_seq)
        train_loader = DataLoader(
            train_dataset, 
            batch_size=self.batch_size, 
            shuffle=True,
            drop_last=True
        )
        
        val_loader = None
        if X_val_seq is not None and len(X_val_seq) > 0:
            val_dataset = SequenceDataset(X_val_seq)
            val_loader = DataLoader(val_dataset, batch_size=self.batch_size)
        
        # Entraînement avec early stopping
        best_val_loss = float('inf')
        patience_counter = 0
        history = {'train_loss': [], 'val_loss': []}
        
        logger.info(f"Début entraînement: {self.epochs} époques max")
        
        for epoch in range(self.epochs):
            train_loss = self.train_epoch(train_loader)
            history['train_loss'].append(train_loss)
            
            log_msg = f"Epoch {epoch+1}/{self.epochs} - Train Loss: {train_loss:.6f}"
            
            if val_loader is not None:
                val_loss = self.validate(val_loader)
                history['val_loss'].append(val_loss)
                self.scheduler.step(val_loss)
                log_msg += f" - Val Loss: {val_loss:.6f}"
                
                # Early stopping
                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    # Sauvegarde du meilleur modèle
                    self.best_model_state = self.model.state_dict().copy()
                else:
                    patience_counter += 1
                    if patience_counter >= self.patience:
                        logger.info(f"Early stopping à l'époque {epoch+1}")
                        # Restaurer meilleur modèle
                        self.model.load_state_dict(self.best_model_state)
                        break
            
            logger.info(log_msg)
        
        # Calcul du seuil sur données d'entraînement (erreur max = normal)
        self._compute_threshold(X_train_seq)
        
        return history
    
    def _compute_threshold(self, X_train_seq: np.ndarray, percentile: float = 95):
        """Calcule le seuil basé sur les erreurs d'entraînement."""
        self.model.eval()
        errors = []
        
        dataset = SequenceDataset(X_train_seq)
        loader = DataLoader(dataset, batch_size=self.batch_size)
        
        with torch.no_grad():
            for batch_X, _ in loader:
                batch_X = batch_X.to(self.device)
                reconstructed = self.model(batch_X)
                
                # Erreur MSE par séquence
                mse = torch.mean((reconstructed - batch_X) ** 2, dim=(1, 2))
                errors.extend(mse.cpu().numpy())
        
        errors = np.array(errors)
        self.threshold = np.percentile(errors, percentile)
        logger.info(f"Seuil calculé (percentile {percentile}): {self.threshold:.6f}")
        
        return self.threshold
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Prédiction et scores d'anomalie.
        
        Args:
            X: Données à prédire (séquences ou features brutes)
            
        Returns:
            Prédictions binaires, Scores d'anomalie (erreur MSE)
        """
        self.model.eval()
        
        # Créer séquences si nécessaire
        if X.ndim == 2:
            X_seq, _ = self.create_sequences(X)
        else:
            X_seq = X
        
        dataset = SequenceDataset(X_seq)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        
        errors = []
        with torch.no_grad():
            for batch_X, _ in loader:
                batch_X = batch_X.to(self.device)
                reconstructed = self.model(batch_X)
                
                mse = torch.mean((reconstructed - batch_X) ** 2, dim=(1, 2))
                errors.extend(mse.cpu().numpy())
        
        errors = np.array(errors)
        self.reconstruction_errors = errors
        
        # Binarisation avec seuil
        predictions = (errors > self.threshold).astype(int)
        
        return predictions, errors
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> Dict[str, float]:
        """
        Évaluation complète.
        
        Note: y_test doit correspondre aux séquences créées à partir de X_test.
        """
        # Créer séquences avec labels
        X_seq, y_seq = self.create_sequences(X_test, y_test)
        
        # Prédiction
        y_pred, anomaly_scores = self.predict(X_seq)
        
        # Métriques
        metrics = {
            'roc_auc': roc_auc_score(y_seq, anomaly_scores),
            'f1_score': f1_score(y_seq, y_pred),
            'precision': precision_score(y_seq, y_pred),
            'recall': recall_score(y_seq, y_pred),
            'fpr': self._calculate_fpr(y_seq, y_pred),
            'threshold_used': self.threshold
        }
        
        logger.info("=== Résultats LSTM Autoencoder ===")
        for metric, value in metrics.items():
            if isinstance(value, float):
                logger.info(f"{metric}: {value:.4f}")
        
        return metrics, y_seq, y_pred, anomaly_scores
    
    def _calculate_fpr(self, y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """Calcule le False Positive Rate."""
        tn = np.sum((y_true == 0) & (y_pred == 0))
        fp = np.sum((y_true == 0) & (y_pred == 1))
        return fp / (fp + tn) if (fp + tn) > 0 else 0.0
    
    def save_model(self, filepath: str) -> None:
        """Sauvegarde le modèle PyTorch."""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'threshold': self.threshold,
            'config': {
                'input_size': self.model.input_size,
                'hidden_size': self.model.hidden_size,
                'num_layers': self.model.num_layers,
                'sequence_length': self.sequence_length
            }
        }, filepath)
        logger.info(f"Modèle sauvegardé: {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Charge un modèle PyTorch."""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.threshold = checkpoint['threshold']
        logger.info(f"Modèle chargé: {filepath}")