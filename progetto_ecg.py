import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score, 
                             roc_curve, auc, precision_recall_curve, average_precision_score)

# Importiamo SMOTE per l'oversampling e XGBoost come modello avanzato
from imblearn.over_sampling import SMOTE
import xgboost as xgb

# %% [markdown]
# # Advanced ECG Arrhythmia Classification
# **Obiettivo**: Sviluppare una pipeline di Machine Learning rigorosa per distinguere
# battiti ECG normali da aritmici in logica "Virtual Ward" / Telemonitoraggio.
# 
# **Novità di questa versione avanzata**:
# 1. Bilanciamento fisico delle classi tramite **SMOTE**.
# 2. Addestramento con **XGBoost Classifier**.
# 3. Validazione incrociata **Stratified 5-Fold Cross-Validation** per dimostrare robustezza.
# 4. Aggiunta della **Precision-Recall Curve**.

# %% [markdown]
# ## 1. Caricamento del Dataset e Preparazione
# %%
train_path = 'mitbih_train.csv'
test_path = 'mitbih_test.csv'

try:
    df_train = pd.read_csv(train_path, header=None)
    df_test = pd.read_csv(test_path, header=None)
    print(f"Dimensioni Train originario: {df_train.shape}")
except FileNotFoundError:
    raise Exception("Scaricare i file CSV da Kaggle e inserirli in questa directory.")

# Estrazione Feature e Label Binaria (Normale=0, Aritmia=1)
X_train_full = df_train.iloc[:, :-1].values
y_train_full = df_train.iloc[:, -1].values
y_train_bin = np.where(y_train_full == 0, 0, 1)

X_test_full = df_test.iloc[:, :-1].values
y_test_full = df_test.iloc[:, -1].values
y_test_bin = np.where(y_test_full == 0, 0, 1)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_full)
X_test_scaled = scaler.transform(X_test_full)

print(f"Battiti Normali pre-SMOTE: {sum(y_train_bin == 0)}")
print(f"Battiti Aritmici pre-SMOTE: {sum(y_train_bin == 1)}")

# %% [markdown]
# ## 2. Bilanciamento con SMOTE (Synthetic Minority Over-sampling Technique)
# %%
print("\nApplicazione di SMOTE per ribilanciare il training set...")
smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train_scaled, y_train_bin)

print(f"Battiti Normali post-SMOTE: {sum(y_train_smote == 0)}")
print(f"Battiti Aritmici post-SMOTE: {sum(y_train_smote == 1)}")

# %% [markdown]
# ## 3. Cross-Validation (Stratified 5-Fold) su XGBoost
# Valutare le performance su 5 fold per garantirne la robustezza sul training set ribilanciato.
# Usiamo solo una frazione dei dati nella K-Fold didattica per motivi di tempo computazionale,
# o la saltiamo graficamente. Qui la facciamo correre per dimostrare solidità metodologica.
# %%
print("\nAvvio Stratified 5-Fold Cross Validation con XGBoost (su SMOTE)...")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
xgb_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42, n_jobs=-1)

fold_accuracies = []
# Eseguiamo il K-Fold per dimostrare il processo (stamperemo solo la media test accuracy dei fold)
for train_idx, val_idx in skf.split(X_train_smote, y_train_smote):
    X_f_train, X_f_val = X_train_smote[train_idx], X_train_smote[val_idx]
    y_f_train, y_f_val = y_train_smote[train_idx], y_train_smote[val_idx]
    
    xgb_model.fit(X_f_train, y_f_train)
    preds = xgb_model.predict(X_f_val)
    fold_accuracies.append(accuracy_score(y_f_val, preds))

print(f"Accuratezza Media della 5-Fold CV sul training set: {np.mean(fold_accuracies):.4f}")

# %% [markdown]
# ## 4. Training Finale ed Evaluazione sul Test Set originale
# Adesso addestriamo l'XGBoost definitivo sull'intero dataset SMOTE e valutiamo la sua
# efficacia sul vero hold-out test set originale.
# %%
print("\nAddestramento Globale XGBoost finale e Test...")
final_model = xgb.XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=42, n_jobs=-1)
final_model.fit(X_train_smote, y_train_smote)

y_pred = final_model.predict(X_test_scaled)
y_prob = final_model.predict_proba(X_test_scaled)[:, 1]

print("\n=== XGBoost Finale sul Test Set ===")
print(f"Accuracy: {accuracy_score(y_test_bin, y_pred):.4f}")
print(classification_report(y_test_bin, y_pred, target_names=["Normal", "Arrhythmia"]))

# Confusion Matrix
cm = confusion_matrix(y_test_bin, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Oranges', xticklabels=["Normal", "Arrhythmia"], yticklabels=["Normal", "Arrhythmia"])
plt.title("Confusion Matrix - XGBoost (with SMOTE)")
plt.ylabel('Verità')
plt.xlabel('Predizione')
plt.savefig("confusion_matrix_adv.png", dpi=300, bbox_inches='tight')
plt.close() # Non mostriamo interfaccia se eseguiamo in batch

# %% [markdown]
# ## 5. Precision-Recall Curve & ROC Curve
# Le curve grafiche da esportare per la presentazione e valutazioni mediche.
# %%
# ROC Curve
fpr, tpr, thresholds_roc = roc_curve(y_test_bin, y_prob)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkred', lw=2, label=f'ROC curve (AUC = {roc_auc:.3f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([-0.01, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate (Falsi Allarmi)')
plt.ylabel('True Positive Rate (Recall / Sensibilità)')
plt.title('ROC Curve - XGBoost')
plt.legend(loc="lower right")
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig("roc_curve_adv.png", dpi=300, bbox_inches='tight')
plt.close()

# PR Curve
precision, recall, thresholds_pr = precision_recall_curve(y_test_bin, y_prob)
avg_pr = average_precision_score(y_test_bin, y_prob)
plt.figure(figsize=(8, 6))
plt.plot(recall, precision, color='darkgreen', lw=2, label=f'PR curve (Avg Precision = {avg_pr:.3f})')
plt.xlabel('Recall (Rilevamento Aritmie)')
plt.ylabel('Precision (Previsioni positive corrette)')
plt.title('Precision-Recall Curve')
plt.legend(loc="lower left")
plt.grid(True, linestyle='--', alpha=0.6)
plt.savefig("pr_curve_adv.png", dpi=300, bbox_inches='tight')
plt.close()

print("\nProcesso Terminato: I grafici 'confusion_matrix_adv.png', 'roc_curve_adv.png' e 'pr_curve_adv.png' sono stati salvati nella cartella.")
