# Ensemble Learning : Stacking 2 Niveaux vs Modeles Individuels en R

## Description du Projet

Ce projet implemente et compare une architecture de **Stacking a 2 niveaux** avec des modeles individuels pour la prediction des prix immobiliers, en utilisant le dataset **Ames Housing** et le langage **R**.

L'objectif est de demontrer que la combinaison intelligente de modeles diversifies (ensemble learning) surpasse les modeles utilises individuellement, tout en analysant les compromis performance/temps d'entrainement.

---

## Structure du Projet

```
ensemble_ml_Stacking/
  README.md                            # Ce fichier
  data/
    README.md                          # Instructions pour le dataset
  notebooks/
    stacking_analysis.R                # Script R principal (complet, ~830 lignes)
  diagrams/
    stacking_architecture.drawio       # Diagramme draw.io
  images/
    01_price_distribution.png          # Distribution des prix de vente
    02_top_correlations.png            # Top 15 features correlees
    03_correlation_matrix.png          # Matrice de correlation OOF (corrplot)
    04_correlation_heatmap.png         # Heatmap correlation (ggplot2)
    05_oof_distributions.png           # Distributions OOF par modele
    06_accuracy_comparison.png         # Comparaison accuracy (barplot)
    07_roc_curves.png                  # Courbes ROC superposees
    08_training_times.png              # Temps d'entrainement
    09_performance_vs_time.png         # Compromis performance vs temps
    10_multi_metric.png                # Comparaison multi-metriques
    11_meta_features_heatmap.png       # Heatmap des meta-features
```

---

## Installation et Execution

### Prerequis
- **R** (>= 4.0)

### Installer les packages R

```r
install.packages(c(
  "caret", "randomForest", "e1071", "kernlab", "class", "naivebayes",
  "glmnet", "xgboost", "ggplot2", "corrplot", "reshape2",
  "dplyr", "tidyr", "pROC", "scales", "gridExtra",
  "data.table", "AmesHousing"
))
```

### Executer le script

```bash
git clone https://github.com/amine-dubs/ensemble_ml_Stacking.git
cd ensemble_ml_Stacking
Rscript notebooks/stacking_analysis.R
```

Le script genere automatiquement les **11 graphiques PNG** dans le dossier `images/`.

**Alternative** : Ouvrir `notebooks/stacking_analysis.R` dans RStudio ou VS Code et executer section par section.

> **Note** : Le dataset est charge automatiquement via le package R `AmesHousing` - pas besoin de fichier CSV separe.

---

## Architecture du Stacking

### Niveau 0 - 5 modeles de base diversifies

| Modele | Justification |
|--------|---------------|
| **Random Forest** | Robuste, gere bien les non-linearites, faible variance (bagging) |
| **SVM (Radial)** | Excellent en haute dimension, frontieres de decision complexes |
| **Regression Logistique** | Modele lineaire simple, diversite avec les non-lineaires |
| **KNN** | Approche instance-based, capture les patterns locaux |
| **Naive Bayes** | Hypothese d'independance, perspective unique |

### Niveau 1 - 2 meta-modeles

| Meta-Modele | Avantages |
|-------------|-----------|
| **Ridge (L2)** | Simple, interpretable, regularisation empeche l'overfitting |
| **XGBoost** | Capture les interactions non-lineaires entre predictions de base |

### Comparaison Stacking OOF vs Blending

| Aspect | Stacking (OOF) | Blending (Holdout) |
|--------|----------------|-------------------|
| Methode | Validation croisee K-fold | Split train/validation fixe |
| Donnees utilisees | 100% | ~75% seulement |
| Variance | Plus faible | Plus elevee |
| Risque overfitting | Plus faible | Plus eleve |

---

## Methodologie

1. **Pretraitement** : Imputation mediane, one-hot encoding (dummyVars), suppression NZV, normalisation centrage-reduction, cible binaire (High/Low)
2. **Out-of-Fold (OOF)** : Validation croisee 5-fold stratifiee pour generer les meta-features sans data leakage
3. **Meta-modeles** : Ridge (cv.glmnet, alpha=0) et XGBoost (parametres conservateurs) entraines sur les predictions OOF
4. **Blending** : Comparaison avec approche holdout (75/25 split du train set)
5. **Evaluation** : Accuracy, AUC-ROC, Precision, Recall, F1-Score, temps d'entrainement

---

## Visualisations Produites (11 graphiques)

1. Distribution des prix de vente (histogramme + mediane)
2. Top 15 features correlees avec Sale_Price
3. Matrice de correlation des predictions OOF (corrplot) - montre la diversite
4. Heatmap de correlation (ggplot2) - version detaillee
5. Distributions OOF des probabilites par modele
6. Comparaison des accuracy (barplot : Stacking vs Individuels vs Blending)
7. Courbes ROC superposees pour tous les modeles
8. Temps d'entrainement par modele
9. Compromis performance vs temps (scatter plot)
10. Comparaison multi-metriques (Accuracy, AUC, F1 groupes)
11. Heatmap des meta-features (predictions de base pour 50 maisons)

---

## Concepts Cles

### Pourquoi le Stacking fonctionne ?
1. **Diversite** : Des modeles aux hypotheses differentes capturent des patterns complementaires
2. **Correction d'erreurs** : Le meta-modele apprend a corriger les faiblesses de chaque modele de base
3. **Reduction de variance** : La combinaison reduit la variance globale

### Pourquoi la validation OOF ?
- **Evite le data leakage** : Chaque prediction est faite sur des donnees non vues
- **Utilise 100% des donnees** : Contrairement au blending qui perd des donnees
- **Estimations plus stables** : Moyenne sur K folds reduit la variance

---

## References

- Wolpert, D.H. (1992). *Stacked Generalization*. Neural Networks.
- Breiman, L. (1996). *Stacked Regressions*. Machine Learning.
- De Cock, D. (2011). *Ames, Iowa: Alternative to the Boston Housing Data*. Journal of Statistics Education.
- Hastie, T., Tibshirani, R., Friedman, J. (2009). *The Elements of Statistical Learning*. Springer.

---

## Auteur

- **GitHub** : [amine-dubs](https://github.com/amine-dubs)

## Licence

Ce projet est sous licence MIT.