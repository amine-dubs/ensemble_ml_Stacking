# 🏗️ Ensemble Learning : Stacking 2 Niveaux vs Modèles Individuels en R

## 📋 Description du Projet

Ce projet implémente et compare une architecture de **Stacking à 2 niveaux** avec des modèles individuels pour la prédiction des prix immobiliers, en utilisant le dataset **Ames Housing**.

L'objectif est de démontrer que la combinaison intelligente de modèles diversifiés (ensemble learning) surpasse les modèles utilisés individuellement, tout en analysant les compromis performance/temps d'entraînement.

---

## 🏛️ Architecture du Stacking

```
┌─────────────────────────────────────────────────────────────┐
│                    DONNÉES D'ENTRÉE                         │
│               (Ames Housing Dataset)                        │
└──────────────────────┬──────────────────────────────────────┘
                       │
          ┌────────────┼────────────┐
          │     NIVEAU 0 (Base)     │
          │   5 Modèles Diversifiés │
          ├─────────────────────────┤
          │  🌲 Random Forest       │
          │  📊 SVM (Radial)        │
          │  📈 Régression Logist.  │
          │  🎯 KNN                 │
          │  📉 Naive Bayes         │
          └────────────┬────────────┘
                       │
              Out-of-Fold Predictions
              (Validation Croisée 5-Fold)
                       │
          ┌────────────┼────────────┐
          │    NIVEAU 1 (Meta)      │
          │   2 Meta-Modèles        │
          ├─────────────────────────┤
          │  🔷 Ridge Regression    │
          │  🚀 XGBoost             │
          └────────────┬────────────┘
                       │
              Prédictions Finales
```

### Pourquoi ces choix ?

| Modèle | Rôle | Justification |
|--------|------|---------------|
| **Random Forest** | Base (Niveau 0) | Robuste, gère bien les non-linéarités, faible variance grâce au bagging |
| **SVM** | Base (Niveau 0) | Excellent en haute dimension, frontières de décision complexes |
| **Régression Logistique** | Base (Niveau 0) | Modèle linéaire simple → diversité avec les modèles non-linéaires |
| **KNN** | Base (Niveau 0) | Approche instance-based, capture les patterns locaux |
| **Naive Bayes** | Base (Niveau 0) | Hypothèse d'indépendance → très différent des autres modèles |
| **Ridge** | Meta (Niveau 1) | Régularisation L2 empêche le sur-apprentissage sur les méta-features |
| **XGBoost** | Meta (Niveau 1) | Peut capturer les interactions non-linéaires entre prédictions de base |

### Stacking vs Blending

| Aspect | Stacking (OOF) | Blending (Holdout) |
|--------|----------------|-------------------|
| **Méthode** | Validation croisée K-fold | Split train/validation fixe |
| **Données utilisées** | 100% pour entraînement | ~70-80% seulement |
| **Variance** | Plus faible (moyenne sur K folds) | Plus élevée (1 seul split) |
| **Complexité** | Plus élevée | Plus simple |
| **Risque overfitting** | Plus faible | Plus élevé |

---

## 📁 Structure du Projet

```
ensemble_ml_Stacking/
├── README.md                          # Ce fichier
├── data/
│   └── AmesHousing.csv              # Dataset Ames Housing
├── notebooks/
│   └── stacking_analysis.ipynb      # Notebook R principal
├── diagrams/
│   └── stacking_architecture.drawio # Diagramme draw.io
└── images/
    └── (graphiques exportés)        # Visualisations générées
```

---

## 📊 Dataset : Ames Housing

- **Source** : [Ames Housing Dataset](https://www.kaggle.com/datasets/prevek18/ames-housing-dataset) (Dean De Cock, 2011)
- **Taille** : ~2930 observations, 82 variables
- **Cible** : `SalePrice` (prix de vente) → transformé en classification binaire (prix élevé / bas par rapport à la médiane)
- **Pourquoi ce dataset ?** : Riche en features mixtes (numériques + catégorielles), taille suffisante pour le stacking, problème réaliste

---

## 🚀 Installation & Exécution

### Prérequis

- **R** (≥ 4.0)
- **IRkernel** (pour exécuter R dans Jupyter)
- **Jupyter Notebook** / **VS Code** avec extension Jupyter

### Installation des packages R

```r
install.packages(c(
  "caret", "randomForest", "e1071", "class", "naivebayes",
  "glmnet", "xgboost", "ggplot2", "corrplot", "reshape2",
  "dplyr", "tidyr", "pROC", "knitr", "scales", "gridExtra",
  "data.table", "AmesHousing"
))
```

### Installation IRkernel (si pas déjà fait)

```r
install.packages('IRkernel')
IRkernel::installspec()
```

### Exécution

1. Cloner le dépôt :
```bash
git clone https://github.com/amine-dubs/ensemble_ml_Stacking.git
cd ensemble_ml_Stacking
```

2. Ouvrir le notebook :
```bash
jupyter notebook notebooks/stacking_analysis.ipynb
```
Ou ouvrir dans VS Code avec l'extension Jupyter.

---

## 📈 Résultats Attendus

### Métriques de Comparaison

| Métrique | Description |
|----------|-------------|
| **Accuracy** | Taux de classification correcte |
| **AUC-ROC** | Capacité de discrimination |
| **F1-Score** | Équilibre précision/rappel |
| **Temps d'entraînement** | Coût computationnel |

### Visualisations Produites

1. **Matrice de corrélation** des prédictions Niveau 0 → montre la diversité des modèles
2. **Comparaison des performances** (barplots, radar charts)
3. **Courbes ROC** superposées
4. **Analyse du gain** de performance du stacking vs modèles individuels
5. **Analyse des temps** d'entraînement (compromis performance/coût)
6. **Heatmap** des méta-features

---

## 🔬 Méthodologie

### 1. Prétraitement
- Imputation des valeurs manquantes (médiane/mode)
- Encodage des variables catégorielles (one-hot)
- Normalisation des features numériques
- Transformation de `SalePrice` en variable binaire (classification)

### 2. Validation Croisée Out-of-Fold (OOF)
```
Pour chaque fold k (k=1..5) :
  1. Entraîner chaque modèle de base sur les folds ≠ k
  2. Prédire sur le fold k → ces prédictions sont les méta-features
  3. Prédire sur le test set → moyenner sur les K folds
```

### 3. Entraînement du Meta-Modèle
- Les prédictions OOF du train servent de features d'entrée
- Le meta-modèle apprend à combiner optimalement les prédictions
- Évaluation sur le test set avec les prédictions moyennées

### 4. Blending (Comparaison)
- Split : 60% train / 20% blend / 20% test
- Modèles de base entraînés sur train, prédictions sur blend set
- Meta-modèle entraîné sur blend predictions, évalué sur test

---

## 🧠 Concepts Clés

### Pourquoi le Stacking fonctionne ?
1. **Diversité** : Des modèles aux hypothèses différentes capturent des patterns complémentaires
2. **Correction d'erreurs** : Le meta-modèle apprend à corriger les faiblesses de chaque modèle de base
3. **Réduction de variance** : La combinaison réduit la variance globale (théorème de la sagesse des foules)

### Pourquoi la validation OOF ?
- **Évite le data leakage** : Chaque prédiction est faite sur des données non vues pendant l'entraînement
- **Utilise 100% des données** : Contrairement au blending qui "perd" des données pour le blend set
- **Estimations plus stables** : Moyenne sur K folds réduit la variance

---

## 👤 Auteur

- **GitHub** : [amine-dubs](https://github.com/amine-dubs)

## 📄 Licence

Ce projet est sous licence MIT.

---

## 📚 Références

- Wolpert, D.H. (1992). *Stacked Generalization*. Neural Networks.
- Breiman, L. (1996). *Stacked Regressions*. Machine Learning.
- De Cock, D. (2011). *Ames, Iowa: Alternative to the Boston Housing Data*. Journal of Statistics Education.
- Hastie, T., Tibshirani, R., & Friedman, J. (2009). *The Elements of Statistical Learning*. Springer.
