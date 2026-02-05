# Network Anomaly Detection for DDoS Attacks

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)](https://pytorch.org/)


## 🎯 Objectifs

Ce projet implémente une **comparaison rigoureuse** de deux paradigmes de détection d'intrusion non-supervisée :

1. **Isolation Forest** — Baseline machine learning efficace pour données tabulaires
2. **LSTM Autoencoder** — Apprentissage profond séquentiel pour modélisation temporelle

**Hypothèse**: Les modèles séquentiels (LSTM) capturent mieux les dépendances temporelles du trafic réseau, améliorant la détection des attaques DDoS distribuées et lentes.

## Méthodologie

### Dataset: CIC-IDS-2017
- **Source**: Canadian Institute for Cybersecurity, UNB
- **Volume**: 2.8M+ flux réseau, 80 features
- **Attaques**: DDoS, DoS, Brute Force, Web Attacks, Infiltration
- **Réalisme**: Trafic généré dans un environnement réel (12h de capture)

### Protocole Expérimental

| Aspect | Méthode | Justification |
|--------|---------|---------------|
| **Entraînement** | Uniquement trafic `BENIGN` | Simulation environnement réel (pas d'attaques connues à l'avance) |
| **Test** | `BENIGN` + `ATTACK` | Évaluation réaliste avec FPR/TPR |
| **Validation** | Hold-out 70/30 | Standard industriel, reproductible |
| **Normalisation** | `StandardScaler` fit sur train | Éviter data leakage |
| **Métriques** | ROC-AUC, F1, FPR | Priorité à la détection avec faible taux de faux positifs |

## 🏗️ Architecture du Projet
![alt text](image/architecture.png)

## 🚀 Installation & Exécution

### Prérequis
```bash
# Python 3.10+
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate


# Installation
pip install -r requirements.txt
Dataset CIC-IDS-2017
Télécharger depuis CIC-IDS-2017 et placer dans data/cicids2017/.
Exécution
bash
Copy
# Pipeline complet
python src/main.py
```


## Discussion
1. Choix des Modèles
#### Isolation Forest:
Principe: Isole les anomalies via partitionnement récursif aléatoire
Complexité: O(t⋅n⋅logψ)  où t  arbres, n  échantillons
Avantage: Efficace haute dimension, pas de paramètres de distribution

#### LSTM Autoencoder:
Principe: Compression-décompression séquentielle, anomalie = erreur élevée
Architecture: Encoder-decoder avec mémoire long terme
Avantage: Modélise dépendances temporelles inter-paquets

2. Gestion des Faux Positifs (FPR)
Critique pour les IDS: un FPR > 5% génère des milliers d'alertes/jour dans un grand réseau.
Stratégies employées:
Seuil basé sur percentile 95 des erreurs normales
Early stopping sur validation loss (patience=10)
Gradient clipping (max_norm=1.0) pour stabilité

3. Limites et Perspectives PhD
Table
Copy
Limite Actuelle	Piste de Recherche PhD
Seuil global fixe	Seuil adaptatif par type de flux (HTTP/DNS/SSH)
Features manuelles (CIC-IDS)	Apprentissage de représentations (transformers, graph neural networks)
Concept drift non géré	Détection de drift + fine-tuning incrémental
Zero-day générique	Méta-apprentissage pour adaptation rapide nouvelles attaques
Uniquement DDoS	Multi-class hiérarchique avec séparation attaques connues/inconnues
4. Future Work
Self-Supervised Learning: Contrastive learning sur flux réseau (SimCLR, MoCo)
Graph Neural Networks: Modélisation topologique du réseau (nodes=IPs, edges=flux)
Federated Learning: Entraînement distribué multi-sites sans partage de données
Explicabilité: SHAP/LIME pour explications per-flux (réglementation GDPR)

## Références
Liu, F. T., et al. (2008). Isolation Forest. ICDM.
Hochreiter, S., & Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation.
Sharafaldin, I., et al. (2018). CIC-IDS-2017 Dataset. Computers & Security.
Ring, M., et al. (2019). A Survey of Network-based Intrusion Detection Data Sets. IEEE CSR.
Mirsky, Y., et al. (2018). Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection. NDSS.

---

### Explication et Guide d'Utilisation

#### Pour exécuter ce projet:

1. **Structure de fichiers**: Créez l'arborescence présentée ci-dessus
2. **Dépendances**: Installez via `pip install -r requirements.txt`
3. **Dataset**: Téléchargez CIC-IDS-2017 (8 fichiers CSV) et placez-les dans `data/cicids2017/`
4. **Exécution**: Lancez `python src/main.py`

#### Points forts:

**1. Approche Non-Supervisée Réaliste**
- Entraînement uniquement sur trafic normal (BENIGN)
- Évaluation sur trafic mixte (normal + attaques)
- Simule un déploiement réel où les attaques futures sont inconnues

**2. Comparaison Juste**
- Même prétraitement pour les deux modèles
- Métriques standardisées (ROC-AUC, F1, FPR)
- Séparation train/test temporelle (pas de fuite de données)

**3. LSTM pour Séries Temporelles**
- Modélisation des dépendances entre flux consécutifs
- Détection par erreur de reconstruction (anomalies = imprévisibles)
- Architecture encoder-decoder avec régularisation

**4. Évaluation IDS Professionnelle**
- FPR (False Positive Rate) priorisé critique pour les SOC (Security Operations Centers)
- Courbes ROC et Precision-Recall
- Matrices de confusion détaillées

# Auteur
ZEMBA Wendemi Brice Roméo