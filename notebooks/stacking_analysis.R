# ============================================================================
# STACKING 2 NIVEAUX vs MODÈLES INDIVIDUELS - Analyse Complète en R
# ============================================================================
# Auteur: Projet Ensemble ML
# Dataset: Ames Housing (AmesHousing package)
# ============================================================================

# Output directory for plots
output_dir <- "images"
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

# ============================================================================
# 1. CONFIGURATION DE L'ENVIRONNEMENT
# ============================================================================
.libPaths(c(Sys.getenv('R_LIBS_USER'), .libPaths()))

load_pkg <- function(pkg) {
  if (!requireNamespace(pkg, quietly = TRUE)) {
    install.packages(pkg, repos = "https://cloud.r-project.org",
                     lib = Sys.getenv('R_LIBS_USER'))
  }
  library(pkg, character.only = TRUE)
}

packages <- c("caret", "randomForest", "e1071", "kernlab", "class",
              "naivebayes", "glmnet", "xgboost", "ggplot2", "corrplot",
              "reshape2", "dplyr", "tidyr", "pROC", "scales",
              "gridExtra", "data.table", "AmesHousing")

invisible(lapply(packages, load_pkg))

set.seed(42)

cat("✅ Tous les packages chargés avec succès !\n")
cat("R version:", R.version.string, "\n\n")

# ============================================================================
# 2. CHARGEMENT DES DONNÉES
# ============================================================================
ames_raw <- AmesHousing::make_ames()

cat("📊 Dimensions du dataset:\n")
cat("  Observations:", nrow(ames_raw), "\n")
cat("  Variables:", ncol(ames_raw), "\n\n")

cat("📋 Types de variables:\n")
types <- sapply(ames_raw, class)
cat("  Numériques:", sum(types %in% c("integer", "numeric")), "\n")
cat("  Facteurs:", sum(types == "factor"), "\n\n")

cat("💰 Variable cible (Sale_Price):\n")
cat("  Min:", min(ames_raw$Sale_Price), "\n")
cat("  Médiane:", median(ames_raw$Sale_Price), "\n")
cat("  Moyenne:", round(mean(ames_raw$Sale_Price)), "\n")
cat("  Max:", max(ames_raw$Sale_Price), "\n\n")

# EDA Plot 1: Distribution des prix
png(file.path(output_dir, "01_price_distribution.png"), width = 800, height = 600)
p1 <- ggplot(ames_raw, aes(x = Sale_Price)) +
  geom_histogram(bins = 50, fill = "#3498db", color = "white", alpha = 0.8) +
  geom_vline(xintercept = median(ames_raw$Sale_Price), 
             color = "red", linetype = "dashed", size = 1.2) +
  annotate("text", x = median(ames_raw$Sale_Price) + 30000, y = 120,
           label = paste("Médiane =", scales::dollar(median(ames_raw$Sale_Price))),
           color = "red", fontface = "bold", size = 4) +
  labs(title = "Distribution des Prix de Vente",
       subtitle = "La ligne rouge indique la médiane (seuil de classification)",
       x = "Prix de Vente ($)", y = "Fréquence") +
  scale_x_continuous(labels = scales::dollar) +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold", size = 14))
print(p1)
dev.off()
cat("✅ Plot 1 saved: 01_price_distribution.png\n")

# EDA Plot 2: Top features corrélées
numeric_cols <- ames_raw %>% select(where(is.numeric))
cors <- cor(numeric_cols, use = "complete.obs")
sale_cors <- sort(abs(cors["Sale_Price", ]), decreasing = TRUE)

top_cors <- data.frame(
  Variable = names(sale_cors[2:16]),
  Correlation = as.numeric(sale_cors[2:16])
)
top_cors$Variable <- factor(top_cors$Variable, levels = rev(top_cors$Variable))

png(file.path(output_dir, "02_top_correlations.png"), width = 800, height = 600)
p2 <- ggplot(top_cors, aes(x = Variable, y = Correlation, fill = Correlation)) +
  geom_bar(stat = "identity") +
  coord_flip() +
  scale_fill_gradient(low = "#f39c12", high = "#e74c3c") +
  labs(title = "Top 15 Features Corrélées avec Sale_Price",
       subtitle = "Corrélation absolue (Pearson)",
       x = "", y = "Corrélation absolue") +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold", size = 14),
        legend.position = "none")
print(p2)
dev.off()
cat("✅ Plot 2 saved: 02_top_correlations.png\n\n")

# ============================================================================
# 3. PRÉTRAITEMENT
# ============================================================================
median_price <- median(ames_raw$Sale_Price)
cat("Seuil de classification (médiane):", scales::dollar(median_price), "\n")

ames <- ames_raw %>%
  mutate(Price_Class = factor(ifelse(Sale_Price > median_price, "High", "Low"),
                              levels = c("Low", "High")))

cat("\n📊 Distribution des classes:\n")
print(table(ames$Price_Class))
cat("Proportions:", round(prop.table(table(ames$Price_Class)) * 100, 1), "%\n")

selected_numeric <- c("Overall_Qual", "Gr_Liv_Area", "Garage_Cars", "Garage_Area",
                      "Total_Bsmt_SF", "First_Flr_SF", "Year_Built", "Year_Remod_Add",
                      "Full_Bath", "TotRms_AbvGrd", "Fireplaces", "Mas_Vnr_Area",
                      "BsmtFin_SF_1", "Lot_Area", "Wood_Deck_SF", "Open_Porch_SF",
                      "Second_Flr_SF", "Half_Bath", "Bsmt_Full_Bath")

selected_categorical <- c("Neighborhood", "Bldg_Type", "House_Style", 
                           "Central_Air", "Kitchen_Qual")

ames_selected <- ames %>%
  select(all_of(c(selected_numeric, selected_categorical, "Price_Class")))

cat("\n🔧 Valeurs manquantes avant imputation:\n")
na_counts <- colSums(is.na(ames_selected))
print(na_counts[na_counts > 0])

for (col in selected_numeric) {
  if (any(is.na(ames_selected[[col]]))) {
    ames_selected[[col]][is.na(ames_selected[[col]])] <- median(ames_selected[[col]], na.rm = TRUE)
  }
}

cat("\n✅ Valeurs manquantes après imputation:", sum(is.na(ames_selected)), "\n")

dummies <- dummyVars(Price_Class ~ ., data = ames_selected)
ames_encoded <- predict(dummies, newdata = ames_selected)
ames_encoded <- as.data.frame(ames_encoded)

nzv <- nearZeroVar(ames_encoded)
if (length(nzv) > 0) {
  cat("Suppression de", length(nzv), "features à variance quasi-nulle\n")
  ames_encoded <- ames_encoded[, -nzv]
}

cat("\n📐 Dimensions finales:", nrow(ames_encoded), "×", ncol(ames_encoded), "features\n")

ames_final <- ames_encoded
ames_final$Price_Class <- ames$Price_Class

# ============================================================================
# 4. SPLIT TRAIN / TEST
# ============================================================================
set.seed(42)
train_idx <- createDataPartition(ames_final$Price_Class, p = 0.8, list = FALSE)

X_train <- ames_final[train_idx, -which(names(ames_final) == "Price_Class")]
y_train <- ames_final$Price_Class[train_idx]
X_test  <- ames_final[-train_idx, -which(names(ames_final) == "Price_Class")]
y_test  <- ames_final$Price_Class[-train_idx]

preproc <- preProcess(X_train, method = c("center", "scale"))
X_train_scaled <- predict(preproc, X_train)
X_test_scaled  <- predict(preproc, X_test)

cat("\n📊 Tailles des ensembles:\n")
cat("  Train:", nrow(X_train_scaled), "observations\n")
cat("  Test: ", nrow(X_test_scaled), "observations\n\n")

# ============================================================================
# 5. STACKING NIVEAU 0 : OUT-OF-FOLD PREDICTIONS
# ============================================================================
K <- 5
set.seed(42)
folds <- createFolds(y_train, k = K, list = TRUE, returnTrain = FALSE)

model_names <- c("RandomForest", "SVM", "Logistic", "KNN", "NaiveBayes")

oof_train <- matrix(0, nrow = nrow(X_train_scaled), ncol = length(model_names))
colnames(oof_train) <- model_names

oof_test <- matrix(0, nrow = nrow(X_test_scaled), ncol = length(model_names))
colnames(oof_test) <- model_names

train_times <- numeric(length(model_names))
names(train_times) <- model_names

fold_accuracies <- matrix(0, nrow = K, ncol = length(model_names))
colnames(fold_accuracies) <- model_names

cat("🔄 Démarrage des prédictions Out-of-Fold (5 folds)...\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")

# --- MODÈLE 1: RANDOM FOREST ---
cat("🌲 [1/5] Random Forest...\n")
start_time <- Sys.time()
test_preds_rf <- matrix(0, nrow = nrow(X_test_scaled), ncol = K)

for (k in 1:K) {
  val_idx <- folds[[k]]
  X_fold_train <- X_train_scaled[-val_idx, ]
  y_fold_train <- y_train[-val_idx]
  X_fold_val   <- X_train_scaled[val_idx, ]
  y_fold_val   <- y_train[val_idx]
  
  rf_model <- randomForest(
    x = X_fold_train, y = y_fold_train,
    ntree = 500, mtry = floor(sqrt(ncol(X_fold_train))), importance = FALSE
  )
  
  oof_train[val_idx, "RandomForest"] <- predict(rf_model, X_fold_val, type = "prob")[, "High"]
  test_preds_rf[, k] <- predict(rf_model, X_test_scaled, type = "prob")[, "High"]
  
  fold_pred <- ifelse(oof_train[val_idx, "RandomForest"] > 0.5, "High", "Low")
  fold_accuracies[k, "RandomForest"] <- mean(fold_pred == y_fold_val)
  cat(sprintf("  Fold %d/%d - Accuracy: %.4f\n", k, K, fold_accuracies[k, "RandomForest"]))
}
oof_test[, "RandomForest"] <- rowMeans(test_preds_rf)
train_times["RandomForest"] <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
cat(sprintf("  ✅ Terminé en %.1f sec | Accuracy moyenne: %.4f\n\n",
            train_times["RandomForest"], mean(fold_accuracies[, "RandomForest"])))

# --- MODÈLE 2: SVM ---
cat("📊 [2/5] SVM (Radial)...\n")
start_time <- Sys.time()
test_preds_svm <- matrix(0, nrow = nrow(X_test_scaled), ncol = K)

for (k in 1:K) {
  val_idx <- folds[[k]]
  X_fold_train <- X_train_scaled[-val_idx, ]
  y_fold_train <- y_train[-val_idx]
  X_fold_val   <- X_train_scaled[val_idx, ]
  y_fold_val   <- y_train[val_idx]
  
  train_df <- data.frame(X_fold_train, y = y_fold_train)
  svm_model <- svm(y ~ ., data = train_df, kernel = "radial", probability = TRUE,
                   cost = 1, gamma = 1 / ncol(X_fold_train))
  
  val_pred <- predict(svm_model, X_fold_val, probability = TRUE)
  oof_train[val_idx, "SVM"] <- attr(val_pred, "probabilities")[, "High"]
  test_pred <- predict(svm_model, X_test_scaled, probability = TRUE)
  test_preds_svm[, k] <- attr(test_pred, "probabilities")[, "High"]
  
  fold_pred <- ifelse(oof_train[val_idx, "SVM"] > 0.5, "High", "Low")
  fold_accuracies[k, "SVM"] <- mean(fold_pred == y_fold_val)
  cat(sprintf("  Fold %d/%d - Accuracy: %.4f\n", k, K, fold_accuracies[k, "SVM"]))
}
oof_test[, "SVM"] <- rowMeans(test_preds_svm)
train_times["SVM"] <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
cat(sprintf("  ✅ Terminé en %.1f sec | Accuracy moyenne: %.4f\n\n",
            train_times["SVM"], mean(fold_accuracies[, "SVM"])))

# --- MODÈLE 3: LOGISTIC REGRESSION ---
cat("📈 [3/5] Régression Logistique...\n")
start_time <- Sys.time()
test_preds_lr <- matrix(0, nrow = nrow(X_test_scaled), ncol = K)

for (k in 1:K) {
  val_idx <- folds[[k]]
  X_fold_train <- X_train_scaled[-val_idx, ]
  y_fold_train <- y_train[-val_idx]
  X_fold_val   <- X_train_scaled[val_idx, ]
  y_fold_val   <- y_train[val_idx]
  
  train_df <- data.frame(X_fold_train, y = y_fold_train)
  lr_model <- glm(y ~ ., data = train_df, family = binomial(link = "logit"))
  
  oof_train[val_idx, "Logistic"] <- predict(lr_model, newdata = data.frame(X_fold_val), type = "response")
  test_preds_lr[, k] <- predict(lr_model, newdata = data.frame(X_test_scaled), type = "response")
  
  fold_pred <- ifelse(oof_train[val_idx, "Logistic"] > 0.5, "High", "Low")
  fold_accuracies[k, "Logistic"] <- mean(fold_pred == y_fold_val)
  cat(sprintf("  Fold %d/%d - Accuracy: %.4f\n", k, K, fold_accuracies[k, "Logistic"]))
}
oof_test[, "Logistic"] <- rowMeans(test_preds_lr)
train_times["Logistic"] <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
cat(sprintf("  ✅ Terminé en %.1f sec | Accuracy moyenne: %.4f\n\n",
            train_times["Logistic"], mean(fold_accuracies[, "Logistic"])))

# --- MODÈLE 4: KNN ---
cat("🎯 [4/5] KNN...\n")
start_time <- Sys.time()
test_preds_knn <- matrix(0, nrow = nrow(X_test_scaled), ncol = K)
k_neighbors <- round(sqrt(nrow(X_train_scaled)))
if (k_neighbors %% 2 == 0) k_neighbors <- k_neighbors + 1
cat(sprintf("  Nombre de voisins k = %d\n", k_neighbors))

for (k in 1:K) {
  val_idx <- folds[[k]]
  X_fold_train <- X_train_scaled[-val_idx, ]
  y_fold_train <- y_train[-val_idx]
  X_fold_val   <- X_train_scaled[val_idx, ]
  y_fold_val   <- y_train[val_idx]
  
  knn_ctrl <- trainControl(method = "none", classProbs = TRUE)
  knn_model <- train(x = X_fold_train, y = y_fold_train, method = "knn",
                     tuneGrid = data.frame(k = k_neighbors), trControl = knn_ctrl)
  
  oof_train[val_idx, "KNN"] <- predict(knn_model, X_fold_val, type = "prob")[, "High"]
  test_preds_knn[, k] <- predict(knn_model, X_test_scaled, type = "prob")[, "High"]
  
  fold_pred <- ifelse(oof_train[val_idx, "KNN"] > 0.5, "High", "Low")
  fold_accuracies[k, "KNN"] <- mean(fold_pred == y_fold_val)
  cat(sprintf("  Fold %d/%d - Accuracy: %.4f\n", k, K, fold_accuracies[k, "KNN"]))
}
oof_test[, "KNN"] <- rowMeans(test_preds_knn)
train_times["KNN"] <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
cat(sprintf("  ✅ Terminé en %.1f sec | Accuracy moyenne: %.4f\n\n",
            train_times["KNN"], mean(fold_accuracies[, "KNN"])))

# --- MODÈLE 5: NAIVE BAYES ---
cat("📉 [5/5] Naive Bayes...\n")
start_time <- Sys.time()
test_preds_nb <- matrix(0, nrow = nrow(X_test_scaled), ncol = K)

for (k in 1:K) {
  val_idx <- folds[[k]]
  X_fold_train <- as.data.frame(X_train_scaled[-val_idx, ])
  y_fold_train <- y_train[-val_idx]
  X_fold_val   <- as.data.frame(X_train_scaled[val_idx, ])
  y_fold_val   <- y_train[val_idx]
  
  nb_model <- naive_bayes(x = X_fold_train, y = y_fold_train, usekernel = TRUE)
  
  oof_train[val_idx, "NaiveBayes"] <- predict(nb_model, X_fold_val, type = "prob")[, "High"]
  test_preds_nb[, k] <- predict(nb_model, as.data.frame(X_test_scaled), type = "prob")[, "High"]
  
  fold_pred <- ifelse(oof_train[val_idx, "NaiveBayes"] > 0.5, "High", "Low")
  fold_accuracies[k, "NaiveBayes"] <- mean(fold_pred == y_fold_val)
  cat(sprintf("  Fold %d/%d - Accuracy: %.4f\n", k, K, fold_accuracies[k, "NaiveBayes"]))
}
oof_test[, "NaiveBayes"] <- rowMeans(test_preds_nb)
train_times["NaiveBayes"] <- as.numeric(difftime(Sys.time(), start_time, units = "secs"))
cat(sprintf("  ✅ Terminé en %.1f sec | Accuracy moyenne: %.4f\n\n",
            train_times["NaiveBayes"], mean(fold_accuracies[, "NaiveBayes"])))

cat(paste(rep("=", 60), collapse = ""), "\n")
cat("✅ Toutes les prédictions Out-of-Fold générées !\n")
cat("Matrice OOF train:", nrow(oof_train), "×", ncol(oof_train), "\n")
cat("Matrice OOF test: ", nrow(oof_test), "×", ncol(oof_test), "\n\n")

# ============================================================================
# 6. ANALYSE DES PRÉDICTIONS NIVEAU 0
# ============================================================================
cor_matrix <- cor(oof_train)

cat("📊 Matrice de Corrélation des Prédictions OOF:\n\n")
print(round(cor_matrix, 3))

upper_tri <- cor_matrix[upper.tri(cor_matrix)]
cat(sprintf("\nCorrélation moyenne entre modèles: %.3f\n", mean(upper_tri)))
cat(sprintf("Corrélation min: %.3f | max: %.3f\n\n", min(upper_tri), max(upper_tri)))

# Plot 3: Correlation matrix
png(file.path(output_dir, "03_correlation_matrix.png"), width = 800, height = 700)
corrplot(cor_matrix, method = "color", type = "upper", addCoef.col = "black",
         tl.col = "black", tl.srt = 45,
         col = colorRampPalette(c("#3498db", "white", "#e74c3c"))(200),
         title = "\nCorrélation des Prédictions Niveau 0 (OOF)",
         mar = c(0, 0, 2, 0), number.cex = 1.2, tl.cex = 1.1)
dev.off()
cat("✅ Plot 3 saved: 03_correlation_matrix.png\n")

# Plot 4: Heatmap ggplot
png(file.path(output_dir, "04_correlation_heatmap.png"), width = 800, height = 700)
cor_melted <- reshape2::melt(cor_matrix)
p_corr <- ggplot(cor_melted, aes(x = Var1, y = Var2, fill = value)) +
  geom_tile(color = "white", size = 1) +
  geom_text(aes(label = sprintf("%.3f", value)), size = 5, fontface = "bold") +
  scale_fill_gradient2(low = "#3498db", mid = "white", high = "#e74c3c",
                       midpoint = 0.5, limits = c(0, 1), name = "Corrélation") +
  labs(title = "Heatmap : Corrélation des Prédictions Niveau 0",
       subtitle = "Faible corrélation = haute diversité = meilleur stacking",
       x = "", y = "") +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold", size = 14),
        axis.text.x = element_text(angle = 45, hjust = 1, size = 12),
        axis.text.y = element_text(size = 12))
print(p_corr)
dev.off()
cat("✅ Plot 4 saved: 04_correlation_heatmap.png\n")

# Plot 5: Distribution des prédictions OOF
png(file.path(output_dir, "05_oof_distributions.png"), width = 1000, height = 700)
oof_df <- as.data.frame(oof_train)
oof_df$TrueClass <- y_train
oof_long <- oof_df %>%
  pivot_longer(cols = all_of(model_names), names_to = "Model", values_to = "Probability")

p_dist <- ggplot(oof_long, aes(x = Probability, fill = TrueClass)) +
  geom_density(alpha = 0.6) +
  facet_wrap(~ Model, ncol = 3, scales = "free_y") +
  scale_fill_manual(values = c("Low" = "#3498db", "High" = "#e74c3c"), name = "Classe réelle") +
  geom_vline(xintercept = 0.5, linetype = "dashed", color = "gray40") +
  labs(title = "Distribution des Probabilités Prédites par Modèle (OOF)",
       subtitle = "Seuil de décision = 0.5 (ligne pointillée)",
       x = "P(High)", y = "Densité") +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold", size = 14),
        strip.text = element_text(face = "bold", size = 11))
print(p_dist)
dev.off()
cat("✅ Plot 5 saved: 05_oof_distributions.png\n\n")

# ============================================================================
# 7. STACKING NIVEAU 1: META-MODÈLES
# ============================================================================
y_train_binary <- as.numeric(y_train == "High")

# --- META-MODÈLE 1: RIDGE ---
cat("🔷 Entraînement du Meta-Modèle Ridge...\n")
start_time <- Sys.time()

set.seed(42)
ridge_cv <- cv.glmnet(x = as.matrix(oof_train), y = y_train_binary,
                      family = "binomial", alpha = 0, nfolds = 5, type.measure = "auc")

cat(sprintf("  Lambda optimal: %.6f\n", ridge_cv$lambda.min))

ridge_test_prob <- predict(ridge_cv, newx = as.matrix(oof_test), 
                           s = "lambda.min", type = "response")[, 1]
ridge_test_pred <- ifelse(ridge_test_prob > 0.5, "High", "Low")
ridge_test_pred <- factor(ridge_test_pred, levels = c("Low", "High"))

train_times["Stacking_Ridge"] <- as.numeric(difftime(Sys.time(), start_time, units = "secs")) +
                                  sum(train_times[model_names])

ridge_coefs <- coef(ridge_cv, s = "lambda.min")
cat("\n📊 Coefficients Ridge (poids des modèles de base):\n")
print(as.matrix(ridge_coefs))

# --- META-MODÈLE 2: XGBOOST ---
cat("\n🚀 Entraînement du Meta-Modèle XGBoost...\n")
start_time <- Sys.time()

dtrain_meta <- xgb.DMatrix(data = as.matrix(oof_train), label = y_train_binary)
dtest_meta  <- xgb.DMatrix(data = as.matrix(oof_test))

xgb_params <- list(
  objective = "binary:logistic", eval_metric = "auc",
  max_depth = 2, eta = 0.1, subsample = 0.8,
  colsample_bytree = 1.0, min_child_weight = 5
)

set.seed(42)
xgb_cv <- xgb.cv(params = xgb_params, data = dtrain_meta, nrounds = 500,
                  nfold = 5, early_stopping_rounds = 20, verbose = 0)

best_nrounds <- xgb_cv$best_iteration
if (is.null(best_nrounds) || length(best_nrounds) == 0) {
  # Fallback: find best iteration from evaluation log
  eval_log <- xgb_cv$evaluation_log
  if (!is.null(eval_log)) {
    best_nrounds <- which.max(eval_log$test_auc_mean)
  } else {
    best_nrounds <- 100  # safe default
  }
}
cat(sprintf("  Nombre optimal d'itérations: %d\n", best_nrounds))

xgb_meta <- xgb.train(params = xgb_params, data = dtrain_meta,
                       nrounds = best_nrounds, verbose = 0)

xgb_test_prob <- predict(xgb_meta, dtest_meta)
xgb_test_pred <- ifelse(xgb_test_prob > 0.5, "High", "Low")
xgb_test_pred <- factor(xgb_test_pred, levels = c("Low", "High"))

train_times["Stacking_XGB"] <- as.numeric(difftime(Sys.time(), start_time, units = "secs")) +
                                sum(train_times[model_names])

importance <- xgb.importance(model = xgb_meta)
cat("\n📊 Importance des modèles de base dans XGBoost:\n")
print(importance)

# ============================================================================
# 8. BLENDING
# ============================================================================
cat("\n⚖️ Blending : Approche Holdout Set\n")
cat(paste(rep("=", 50), collapse = ""), "\n\n")

set.seed(42)
n_train_full <- nrow(X_train_scaled)
blend_idx <- sample(1:n_train_full, size = round(0.25 * n_train_full))

X_blend_train <- X_train_scaled[-blend_idx, ]
y_blend_train <- y_train[-blend_idx]
X_blend_val   <- X_train_scaled[blend_idx, ]
y_blend_val   <- y_train[blend_idx]

cat(sprintf("Tailles: Train=%d | Blend=%d | Test=%d\n\n",
            nrow(X_blend_train), nrow(X_blend_val), nrow(X_test_scaled)))

blend_val_preds <- matrix(0, nrow = nrow(X_blend_val), ncol = length(model_names))
colnames(blend_val_preds) <- model_names
blend_test_preds <- matrix(0, nrow = nrow(X_test_scaled), ncol = length(model_names))
colnames(blend_test_preds) <- model_names

start_blend <- Sys.time()

# RF
cat("  🌲 Random Forest...")
rf_blend <- randomForest(x = X_blend_train, y = y_blend_train, ntree = 500)
blend_val_preds[, "RandomForest"] <- predict(rf_blend, X_blend_val, type = "prob")[, "High"]
blend_test_preds[, "RandomForest"] <- predict(rf_blend, X_test_scaled, type = "prob")[, "High"]
cat(" ✅\n")

# SVM
cat("  📊 SVM...")
svm_blend <- svm(y ~ ., data = data.frame(X_blend_train, y = y_blend_train),
                 kernel = "radial", probability = TRUE)
svm_val_p <- predict(svm_blend, X_blend_val, probability = TRUE)
blend_val_preds[, "SVM"] <- attr(svm_val_p, "probabilities")[, "High"]
svm_test_p <- predict(svm_blend, X_test_scaled, probability = TRUE)
blend_test_preds[, "SVM"] <- attr(svm_test_p, "probabilities")[, "High"]
cat(" ✅\n")

# Logistic
cat("  📈 Logistic...")
lr_blend <- glm(y ~ ., data = data.frame(X_blend_train, y = y_blend_train), family = binomial)
blend_val_preds[, "Logistic"] <- predict(lr_blend, newdata = data.frame(X_blend_val), type = "response")
blend_test_preds[, "Logistic"] <- predict(lr_blend, newdata = data.frame(X_test_scaled), type = "response")
cat(" ✅\n")

# KNN
cat("  🎯 KNN...")
knn_blend <- train(x = X_blend_train, y = y_blend_train, method = "knn",
                   tuneGrid = data.frame(k = k_neighbors),
                   trControl = trainControl(method = "none", classProbs = TRUE))
blend_val_preds[, "KNN"] <- predict(knn_blend, X_blend_val, type = "prob")[, "High"]
blend_test_preds[, "KNN"] <- predict(knn_blend, X_test_scaled, type = "prob")[, "High"]
cat(" ✅\n")

# NB
cat("  📉 Naive Bayes...")
nb_blend <- naive_bayes(x = as.data.frame(X_blend_train), y = y_blend_train, usekernel = TRUE)
blend_val_preds[, "NaiveBayes"] <- predict(nb_blend, as.data.frame(X_blend_val), type = "prob")[, "High"]
blend_test_preds[, "NaiveBayes"] <- predict(nb_blend, as.data.frame(X_test_scaled), type = "prob")[, "High"]
cat(" ✅\n")

# Blend Meta Ridge
cat("\n  🔷 Meta-modèle Ridge (Blending)...")
y_blend_binary <- as.numeric(y_blend_val == "High")
ridge_blend <- cv.glmnet(as.matrix(blend_val_preds), y_blend_binary,
                         family = "binomial", alpha = 0, nfolds = 5)
blend_ridge_prob <- predict(ridge_blend, newx = as.matrix(blend_test_preds),
                            s = "lambda.min", type = "response")[, 1]
blend_ridge_pred <- factor(ifelse(blend_ridge_prob > 0.5, "High", "Low"), levels = c("Low", "High"))
cat(" ✅\n")

# Blend Meta XGBoost
cat("  🚀 Meta-modèle XGBoost (Blending)...")
dtrain_blend <- xgb.DMatrix(data = as.matrix(blend_val_preds), label = y_blend_binary)
dtest_blend  <- xgb.DMatrix(data = as.matrix(blend_test_preds))

xgb_blend_cv <- xgb.cv(params = xgb_params, data = dtrain_blend,
                        nrounds = 500, nfold = 5, early_stopping_rounds = 20, verbose = 0)
best_blend_nrounds <- xgb_blend_cv$best_iteration
if (is.null(best_blend_nrounds) || length(best_blend_nrounds) == 0) {
  eval_log_blend <- xgb_blend_cv$evaluation_log
  if (!is.null(eval_log_blend)) {
    best_blend_nrounds <- which.max(eval_log_blend$test_auc_mean)
  } else {
    best_blend_nrounds <- 100
  }
}
xgb_blend_model <- xgb.train(params = xgb_params, data = dtrain_blend,
                              nrounds = best_blend_nrounds, verbose = 0)
blend_xgb_prob <- predict(xgb_blend_model, dtest_blend)
blend_xgb_pred <- factor(ifelse(blend_xgb_prob > 0.5, "High", "Low"), levels = c("Low", "High"))
cat(" ✅\n")

blend_time <- as.numeric(difftime(Sys.time(), start_blend, units = "secs"))
train_times["Blend_Ridge"] <- blend_time
train_times["Blend_XGB"] <- blend_time
cat(sprintf("\n✅ Blending terminé en %.1f sec\n\n", blend_time))

# ============================================================================
# 9. ÉVALUATION COMPLÈTE
# ============================================================================
evaluate_model <- function(y_true, y_pred, y_prob, model_name) {
  cm <- confusionMatrix(y_pred, y_true, positive = "High")
  roc_obj <- roc(as.numeric(y_true == "High"), y_prob, quiet = TRUE)
  data.frame(
    Model = model_name,
    Accuracy = cm$overall["Accuracy"],
    AUC = auc(roc_obj),
    Precision = cm$byClass["Precision"],
    Recall = cm$byClass["Recall"],
    F1 = cm$byClass["F1"],
    stringsAsFactors = FALSE, row.names = NULL
  )
}

results <- list()
for (m in model_names) {
  pred_class <- factor(ifelse(oof_test[, m] > 0.5, "High", "Low"), levels = c("Low", "High"))
  results[[m]] <- evaluate_model(y_test, pred_class, oof_test[, m], m)
}
results[["Stacking_Ridge"]] <- evaluate_model(y_test, ridge_test_pred, ridge_test_prob, "Stacking (Ridge)")
results[["Stacking_XGB"]] <- evaluate_model(y_test, xgb_test_pred, xgb_test_prob, "Stacking (XGBoost)")
results[["Blend_Ridge"]] <- evaluate_model(y_test, blend_ridge_pred, blend_ridge_prob, "Blending (Ridge)")
results[["Blend_XGB"]] <- evaluate_model(y_test, blend_xgb_pred, blend_xgb_prob, "Blending (XGBoost)")

results_df <- do.call(rbind, results)
results_df <- results_df %>% mutate(across(where(is.numeric), ~ round(., 4)))

time_vals <- c(train_times[model_names], train_times["Stacking_Ridge"],
               train_times["Stacking_XGB"], train_times["Blend_Ridge"], train_times["Blend_XGB"])
results_df$Time_sec <- round(time_vals, 2)
results_df <- results_df %>% arrange(desc(Accuracy))

cat("📊 TABLEAU COMPARATIF COMPLET\n")
cat(paste(rep("=", 90), collapse = ""), "\n")
print(results_df, row.names = FALSE)

best_model <- results_df$Model[1]
best_acc <- results_df$Accuracy[1]
cat(sprintf("\n🏆 Meilleur modèle: %s (Accuracy = %.4f)\n\n", best_model, best_acc))

# ============================================================================
# 10. GAIN DE PERFORMANCE
# ============================================================================
individual_results <- results_df %>% filter(Model %in% model_names)
best_individual <- individual_results %>% slice_max(Accuracy, n = 1)
stacking_results <- results_df %>% filter(grepl("Stacking", Model))
best_stacking <- stacking_results %>% slice_max(Accuracy, n = 1)

cat("📊 ANALYSE DU GAIN DE PERFORMANCE\n")
cat(paste(rep("=", 60), collapse = ""), "\n\n")
cat(sprintf("🏅 Meilleur individuel: %s → Accuracy: %.4f | AUC: %.4f | F1: %.4f\n",
            best_individual$Model, best_individual$Accuracy, best_individual$AUC, best_individual$F1))
cat(sprintf("🏆 Meilleur stacking:   %s → Accuracy: %.4f | AUC: %.4f | F1: %.4f\n\n",
            best_stacking$Model, best_stacking$Accuracy, best_stacking$AUC, best_stacking$F1))

gain_acc <- (best_stacking$Accuracy - best_individual$Accuracy) * 100
gain_auc <- (best_stacking$AUC - best_individual$AUC) * 100
gain_f1  <- (best_stacking$F1 - best_individual$F1) * 100

cat(sprintf("📈 Gains: Accuracy: %+.2f pp | AUC: %+.2f pp | F1: %+.2f pp\n\n", gain_acc, gain_auc, gain_f1))

blend_results <- results_df %>% filter(grepl("Blending", Model))
cat("⚖️ Stacking OOF vs Blending:\n")
for (i in 1:nrow(stacking_results)) {
  meta_type <- ifelse(grepl("Ridge", stacking_results$Model[i]), "Ridge", "XGBoost")
  blend_match <- blend_results %>% filter(grepl(meta_type, Model))
  if (nrow(blend_match) > 0) {
    diff <- (stacking_results$Accuracy[i] - blend_match$Accuracy[1]) * 100
    cat(sprintf("   %s: OOF=%.4f vs Blend=%.4f (diff: %+.2f pp)\n",
                meta_type, stacking_results$Accuracy[i], blend_match$Accuracy[1], diff))
  }
}

# ============================================================================
# 11. VISUALISATIONS
# ============================================================================

# Plot 6: Accuracy barplot
png(file.path(output_dir, "06_accuracy_comparison.png"), width = 900, height = 600)
plot_data <- results_df %>%
  select(Model, Accuracy, AUC, F1) %>%
  pivot_longer(cols = c(Accuracy, AUC, F1), names_to = "Metric", values_to = "Value")
plot_data$Type <- case_when(
  grepl("Stacking", plot_data$Model) ~ "Stacking (OOF)",
  grepl("Blending", plot_data$Model) ~ "Blending",
  TRUE ~ "Individuel"
)
model_order <- results_df$Model[order(results_df$Accuracy)]
plot_data$Model <- factor(plot_data$Model, levels = model_order)

p_perf <- ggplot(plot_data %>% filter(Metric == "Accuracy"), 
                 aes(x = Model, y = Value, fill = Type)) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_text(aes(label = sprintf("%.3f", Value)), hjust = -0.1, size = 3.5, fontface = "bold") +
  coord_flip() +
  scale_fill_manual(values = c("Individuel" = "#95a5a6", "Stacking (OOF)" = "#e74c3c", "Blending" = "#f39c12")) +
  scale_y_continuous(limits = c(0, max(plot_data$Value) * 1.08)) +
  labs(title = "Comparaison des Accuracy : Stacking vs Individuels",
       x = "", y = "Accuracy", fill = "Type") +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold", size = 13), legend.position = "bottom")
print(p_perf)
dev.off()
cat("\n✅ Plot 6 saved: 06_accuracy_comparison.png\n")

# Plot 7: ROC curves
png(file.path(output_dir, "07_roc_curves.png"), width = 900, height = 700)
roc_list <- list()
y_test_binary <- as.numeric(y_test == "High")
for (m in model_names) roc_list[[m]] <- roc(y_test_binary, oof_test[, m], quiet = TRUE)
roc_list[["Stacking (Ridge)"]] <- roc(y_test_binary, ridge_test_prob, quiet = TRUE)
roc_list[["Stacking (XGBoost)"]] <- roc(y_test_binary, xgb_test_prob, quiet = TRUE)

roc_data <- data.frame()
for (name in names(roc_list)) {
  r <- roc_list[[name]]
  roc_data <- rbind(roc_data, data.frame(
    FPR = 1 - r$specificities, TPR = r$sensitivities,
    Model = sprintf("%s (AUC=%.3f)", name, auc(r))
  ))
}
colors <- c("#3498db", "#2ecc71", "#f39c12", "#9b59b6", "#1abc9c", "#e74c3c", "#c0392b")
n_models <- length(unique(roc_data$Model))

p_roc <- ggplot(roc_data, aes(x = FPR, y = TPR, color = Model)) +
  geom_line(size = 1.1) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", color = "gray60") +
  scale_color_manual(values = colors[1:n_models]) +
  labs(title = "Courbes ROC : Tous les Modèles", x = "FPR", y = "TPR", color = "Modèle") +
  theme_minimal() + theme(plot.title = element_text(face = "bold", size = 14))
print(p_roc)
dev.off()
cat("✅ Plot 7 saved: 07_roc_curves.png\n")

# Plot 8: Training times
png(file.path(output_dir, "08_training_times.png"), width = 900, height = 600)
time_df <- data.frame(
  Model = results_df$Model, Time = results_df$Time_sec, Accuracy = results_df$Accuracy,
  Type = case_when(grepl("Stacking", results_df$Model) ~ "Stacking (OOF)",
                   grepl("Blending", results_df$Model) ~ "Blending", TRUE ~ "Individuel")
)
time_df$Model <- factor(time_df$Model, levels = time_df$Model[order(time_df$Time)])

p_time <- ggplot(time_df, aes(x = Model, y = Time, fill = Type)) +
  geom_bar(stat = "identity", width = 0.7) +
  geom_text(aes(label = sprintf("%.1fs", Time)), hjust = -0.1, size = 3.5) +
  coord_flip() +
  scale_fill_manual(values = c("Individuel" = "#95a5a6", "Stacking (OOF)" = "#e74c3c", "Blending" = "#f39c12")) +
  labs(title = "Temps d'Entraînement par Modèle", x = "", y = "Temps (secondes)", fill = "Type") +
  theme_minimal() + theme(plot.title = element_text(face = "bold", size = 13), legend.position = "bottom")
print(p_time)
dev.off()
cat("✅ Plot 8 saved: 08_training_times.png\n")

# Plot 9: Performance vs Time tradeoff
png(file.path(output_dir, "09_performance_vs_time.png"), width = 900, height = 600)
p_tradeoff <- ggplot(time_df, aes(x = Time, y = Accuracy, color = Type, label = Model)) +
  geom_point(size = 5, alpha = 0.8) +
  geom_text(aes(label = gsub(" \\(.*", "", Model)), vjust = -1, size = 3.5) +
  scale_color_manual(values = c("Individuel" = "#95a5a6", "Stacking (OOF)" = "#e74c3c", "Blending" = "#f39c12")) +
  labs(title = "Compromis Performance vs Temps", x = "Temps (sec)", y = "Accuracy", color = "Type") +
  theme_minimal() + theme(plot.title = element_text(face = "bold", size = 13), legend.position = "bottom")
print(p_tradeoff)
dev.off()
cat("✅ Plot 9 saved: 09_performance_vs_time.png\n")

# Plot 10: Multi-metric comparison
png(file.path(output_dir, "10_multi_metric.png"), width = 900, height = 600)
multi_metric <- results_df %>%
  select(Model, Accuracy, AUC, F1) %>%
  pivot_longer(cols = c(Accuracy, AUC, F1), names_to = "Metric", values_to = "Value")
key_models <- c(best_individual$Model, "Stacking (Ridge)", "Stacking (XGBoost)",
                "Blending (Ridge)", "Blending (XGBoost)")

p_multi <- ggplot(multi_metric %>% filter(Model %in% key_models), 
                  aes(x = Metric, y = Value, fill = Model)) +
  geom_bar(stat = "identity", position = position_dodge(width = 0.8), width = 0.7) +
  geom_text(aes(label = sprintf("%.3f", Value)), position = position_dodge(width = 0.8), vjust = -0.5, size = 3) +
  scale_fill_manual(values = c(setNames("#95a5a6", best_individual$Model),
                                "Stacking (Ridge)" = "#e74c3c", "Stacking (XGBoost)" = "#c0392b",
                                "Blending (Ridge)" = "#f39c12", "Blending (XGBoost)" = "#e67e22")) +
  scale_y_continuous(limits = c(0, 1.08)) +
  labs(title = "Comparaison Multi-Métriques", x = "", y = "Score", fill = "Modèle") +
  theme_minimal() + theme(plot.title = element_text(face = "bold", size = 14), legend.position = "bottom")
print(p_multi)
dev.off()
cat("✅ Plot 10 saved: 10_multi_metric.png\n")

# Plot 11: Meta-features heatmap
png(file.path(output_dir, "11_meta_features_heatmap.png"), width = 900, height = 800)
set.seed(42)
sample_idx <- sample(1:nrow(oof_test), 50)
heatmap_data <- as.data.frame(oof_test[sample_idx, ])
heatmap_data$TrueClass <- y_test[sample_idx]
heatmap_data$Index <- 1:50
heatmap_long <- heatmap_data %>%
  pivot_longer(cols = all_of(model_names), names_to = "Model", values_to = "Prob_High")

p_heat <- ggplot(heatmap_long, aes(x = Model, y = factor(Index), fill = Prob_High)) +
  geom_tile(color = "white", size = 0.3) +
  scale_fill_gradient2(low = "#3498db", mid = "white", high = "#e74c3c",
                       midpoint = 0.5, limits = c(0, 1), name = "P(High)") +
  facet_grid(TrueClass ~ ., scales = "free_y", space = "free_y",
             labeller = labeller(TrueClass = c("Low" = "Vrai: Low", "High" = "Vrai: High"))) +
  labs(title = "Heatmap des Méta-Features (50 maisons)", x = "Modèle", y = "Maison") +
  theme_minimal() +
  theme(plot.title = element_text(face = "bold", size = 13),
        axis.text.x = element_text(angle = 45, hjust = 1, size = 11),
        axis.text.y = element_blank(),
        strip.text = element_text(face = "bold", size = 11))
print(p_heat)
dev.off()
cat("✅ Plot 11 saved: 11_meta_features_heatmap.png\n\n")

# ============================================================================
# SYNTHÈSE FINALE
# ============================================================================
cat("\n")
cat("╔══════════════════════════════════════════════════════════════════╗\n")
cat("║          SYNTHÈSE : STACKING 2 NIVEAUX vs INDIVIDUELS         ║\n")
cat("╠══════════════════════════════════════════════════════════════════╣\n")
cat("║                                                                ║\n")
cat(sprintf("║  Meilleur individuel : %-35s  ║\n", best_individual$Model))
cat(sprintf("║    Accuracy: %.4f | AUC: %.4f | F1: %.4f              ║\n",
            best_individual$Accuracy, best_individual$AUC, best_individual$F1))
cat("║                                                                ║\n")
cat(sprintf("║  Meilleur stacking   : %-35s  ║\n", best_stacking$Model))
cat(sprintf("║    Accuracy: %.4f | AUC: %.4f | F1: %.4f              ║\n",
            best_stacking$Accuracy, best_stacking$AUC, best_stacking$F1))
cat("║                                                                ║\n")
cat(sprintf("║  Gains: Acc %+.2f pp | AUC %+.2f pp | F1 %+.2f pp          ║\n",
            gain_acc, gain_auc, gain_f1))
cat("║                                                                ║\n")
cat("║  Leçons clés :                                                 ║\n")
cat("║  1. La diversité des modèles de base est CRUCIALE              ║\n")
cat("║  2. L'OOF évite le data leakage et utilise 100% des données   ║\n")
cat("║  3. Le stacking améliore la robustesse des prédictions         ║\n")
cat("║  4. Le coût en temps est compensé par le gain en performance   ║\n")
cat("║  5. Blending est plus simple mais OOF est généralement mieux   ║\n")
cat("║                                                                ║\n")
cat("╚══════════════════════════════════════════════════════════════════╝\n")

cat(sprintf("\n📁 Tous les plots sauvegardés dans: %s\n", output_dir))
cat("✅ Analyse terminée avec succès !\n")
