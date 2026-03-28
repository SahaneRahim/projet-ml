"""
=============================================================================
SCRIPT 3 : MODÈLES SUPERVISÉS
=============================================================================
Ce script entraîne et évalue plusieurs modèles de Machine Learning pour 
prédire la réussite académique des étudiants.

Modèles (selon document) :
- Régression Logistique ✅ (EXIGENCE)
- Arbres de Décision ✅ (EXIGENCE)
- Random Forest
- XGBoost (Gradient Boosting)

Métriques d'évaluation (EXIGENCES) :
- Précision ✅
- Rappel ✅
- F1-score ✅
- Matrice de confusion
- Feature importance

Durée d'exécution : ~5 minutes
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, classification_report, confusion_matrix,
                             roc_curve, auc, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

import os
os.makedirs('results/models', exist_ok=True)

print("=" * 80)
print("🤖 MODÈLES SUPERVISÉS - Prédiction de Réussite")
print("=" * 80)

# =============================================================================
# 1. CHARGEMENT DES DONNÉES
# =============================================================================
print("\n📂 1. CHARGEMENT DES FEATURES...")

features = pd.read_csv('data/processed/features_etudiants.csv')
print(f"   ✅ {len(features):,} étudiants chargés")
print(f"   ✅ {len(features.columns)} features")

# =============================================================================
# 2. PRÉPARATION DES DONNÉES
# =============================================================================
print("\n🔧 2. PRÉPARATION DES DONNÉES POUR ML...")

# Sélectionner les features numériques pour l'entraînement
features_numeriques = [
    'moyenne_generale',
    'note_min',
    'note_max',
    'taux_presence_moyen',
    'ratio_presence_note',
    'moyenne_filiere',
    'progression',
    'ecart_type_notes',
    'nb_matieres_echouees',
    'nb_projets_reussis',
    'moyenne_departement',
    'taux_reussite_departement'
]

# Ajouter moyenne_stages si disponible
if 'moyenne_stages' in features.columns:
    features_numeriques.append('moyenne_stages')

# Préparer X (features) et y (cible)
X = features[features_numeriques].copy()
y = features['reussite'].copy()

# Gérer les valeurs manquantes
X = X.fillna(X.median())

print(f"   📊 Features pour ML : {len(features_numeriques)}")
print(f"   🎯 Variable cible : 'reussite' (0=Échec, 1=Réussite)")

# Afficher la répartition de la variable cible
print(f"\n   Répartition de la variable cible :")
print(f"      - Échec (0)    : {(y == 0).sum():4,} ({(y == 0).sum()/len(y)*100:5.2f}%)")
print(f"      - Réussite (1) : {(y == 1).sum():4,} ({(y == 1).sum()/len(y)*100:5.2f}%)")

# Split train/test (80/20)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n   Division des données :")
print(f"      - Entraînement : {len(X_train):4,} échantillons ({len(X_train)/len(X)*100:.1f}%)")
print(f"      - Test         : {len(X_test):4,} échantillons ({len(X_test)/len(X)*100:.1f}%)")

# Normalisation
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"   ✅ Normalisation appliquée (StandardScaler)")

# =============================================================================
# 3. MODÈLE 1 : RÉGRESSION LOGISTIQUE (EXIGENCE) ⭐
# =============================================================================
print("\n" + "=" * 80)
print("📊 MODÈLE 1 : RÉGRESSION LOGISTIQUE (EXIGENCE)")
print("=" * 80)

print("\n   Entraînement...")
lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_scaled, y_train)

# Prédictions
y_pred_lr = lr_model.predict(X_test_scaled)
y_pred_proba_lr = lr_model.predict_proba(X_test_scaled)[:, 1]

# Métriques (EXIGENCES)
lr_accuracy = accuracy_score(y_test, y_pred_lr)
lr_precision = precision_score(y_test, y_pred_lr)
lr_recall = recall_score(y_test, y_pred_lr)
lr_f1 = f1_score(y_test, y_pred_lr)
lr_auc = roc_auc_score(y_test, y_pred_proba_lr)

print(f"\n   📈 MÉTRIQUES (EXIGENCES) :")
print(f"      - Précision  : {lr_precision:.3f} ⭐")
print(f"      - Rappel     : {lr_recall:.3f} ⭐")
print(f"      - F1-score   : {lr_f1:.3f} ⭐")
print(f"      - Accuracy   : {lr_accuracy:.3f}")
print(f"      - AUC-ROC    : {lr_auc:.3f}")

# Cross-validation
cv_scores_lr = cross_val_score(lr_model, X_train_scaled, y_train, cv=5, scoring='f1')
print(f"\n   🔄 Cross-validation (5-fold) :")
print(f"      - F1-score moyen : {cv_scores_lr.mean():.3f} (±{cv_scores_lr.std():.3f})")

# Feature importance (coefficients)
feature_importance_lr = pd.DataFrame({
    'feature': features_numeriques,
    'importance': abs(lr_model.coef_[0])
}).sort_values('importance', ascending=False)

print(f"\n   🔑 TOP 5 FACTEURS LES PLUS INFLUENTS :")
for i, row in feature_importance_lr.head(5).iterrows():
    print(f"      {i+1}. {row['feature']:30s} : {row['importance']:.4f}")

# =============================================================================
# 4. MODÈLE 2 : ARBRES DE DÉCISION (EXIGENCE) ⭐
# =============================================================================
print("\n" + "=" * 80)
print("🌳 MODÈLE 2 : ARBRES DE DÉCISION (EXIGENCE)")
print("=" * 80)

print("\n   Entraînement...")
dt_model = DecisionTreeClassifier(random_state=42, max_depth=5, min_samples_split=20)
dt_model.fit(X_train, y_train)  # Pas besoin de scaling pour les arbres

# Prédictions
y_pred_dt = dt_model.predict(X_test)
y_pred_proba_dt = dt_model.predict_proba(X_test)[:, 1]

# Métriques
dt_accuracy = accuracy_score(y_test, y_pred_dt)
dt_precision = precision_score(y_test, y_pred_dt)
dt_recall = recall_score(y_test, y_pred_dt)
dt_f1 = f1_score(y_test, y_pred_dt)
dt_auc = roc_auc_score(y_test, y_pred_proba_dt)

print(f"\n   📈 MÉTRIQUES (EXIGENCES) :")
print(f"      - Précision  : {dt_precision:.3f} ⭐")
print(f"      - Rappel     : {dt_recall:.3f} ⭐")
print(f"      - F1-score   : {dt_f1:.3f} ⭐")
print(f"      - Accuracy   : {dt_accuracy:.3f}")
print(f"      - AUC-ROC    : {dt_auc:.3f}")

# Cross-validation
cv_scores_dt = cross_val_score(dt_model, X_train, y_train, cv=5, scoring='f1')
print(f"\n   🔄 Cross-validation (5-fold) :")
print(f"      - F1-score moyen : {cv_scores_dt.mean():.3f} (±{cv_scores_dt.std():.3f})")

# Feature importance
feature_importance_dt = pd.DataFrame({
    'feature': features_numeriques,
    'importance': dt_model.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\n   🔑 TOP 5 FACTEURS LES PLUS INFLUENTS :")
for i, row in feature_importance_dt.head(5).iterrows():
    print(f"      {i+1}. {row['feature']:30s} : {row['importance']:.4f}")

# =============================================================================
# 5. MODÈLE 3 : RANDOM FOREST
# =============================================================================
print("\n" + "=" * 80)
print("🌲 MODÈLE 3 : RANDOM FOREST")
print("=" * 80)

print("\n   Entraînement...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, max_depth=10, n_jobs=-1)
rf_model.fit(X_train, y_train)

# Prédictions
y_pred_rf = rf_model.predict(X_test)
y_pred_proba_rf = rf_model.predict_proba(X_test)[:, 1]

# Métriques
rf_accuracy = accuracy_score(y_test, y_pred_rf)
rf_precision = precision_score(y_test, y_pred_rf)
rf_recall = recall_score(y_test, y_pred_rf)
rf_f1 = f1_score(y_test, y_pred_rf)
rf_auc = roc_auc_score(y_test, y_pred_proba_rf)

print(f"\n   📈 MÉTRIQUES :")
print(f"      - Précision  : {rf_precision:.3f}")
print(f"      - Rappel     : {rf_recall:.3f}")
print(f"      - F1-score   : {rf_f1:.3f}")
print(f"      - Accuracy   : {rf_accuracy:.3f}")
print(f"      - AUC-ROC    : {rf_auc:.3f}")

# Feature importance
feature_importance_rf = pd.DataFrame({
    'feature': features_numeriques,
    'importance': rf_model.feature_importances_
}).sort_values('importance', ascending=False)

print(f"\n   🔑 TOP 5 FACTEURS LES PLUS INFLUENTS :")
for i, row in feature_importance_rf.head(5).iterrows():
    print(f"      {i+1}. {row['feature']:30s} : {row['importance']:.4f}")

# =============================================================================
# 6. MODÈLE 4 : GRADIENT BOOSTING (XGBoost style)
# =============================================================================
print("\n" + "=" * 80)
print("⚡ MODÈLE 4 : GRADIENT BOOSTING")
print("=" * 80)

# Utiliser sklearn's GradientBoostingClassifier (pas besoin d'installer xgboost)
from sklearn.ensemble import GradientBoostingClassifier

print("\n   Entraînement...")
gb_model = GradientBoostingClassifier(n_estimators=100, random_state=42, max_depth=5)
gb_model.fit(X_train, y_train)

# Prédictions
y_pred_gb = gb_model.predict(X_test)
y_pred_proba_gb = gb_model.predict_proba(X_test)[:, 1]

# Métriques
gb_accuracy = accuracy_score(y_test, y_pred_gb)
gb_precision = precision_score(y_test, y_pred_gb)
gb_recall = recall_score(y_test, y_pred_gb)
gb_f1 = f1_score(y_test, y_pred_gb)
gb_auc = roc_auc_score(y_test, y_pred_proba_gb)

print(f"\n   📈 MÉTRIQUES :")
print(f"      - Précision  : {gb_precision:.3f}")
print(f"      - Rappel     : {gb_recall:.3f}")
print(f"      - F1-score   : {gb_f1:.3f}")
print(f"      - Accuracy   : {gb_accuracy:.3f}")
print(f"      - AUC-ROC    : {gb_auc:.3f}")

# =============================================================================
# 7. COMPARAISON DES MODÈLES
# =============================================================================
print("\n" + "=" * 80)
print("📊 COMPARAISON DES MODÈLES")
print("=" * 80)

comparaison = pd.DataFrame({
    'Modèle': ['Régression Logistique ⭐', 'Arbres de Décision ⭐', 'Random Forest', 'Gradient Boosting'],
    'Précision': [lr_precision, dt_precision, rf_precision, gb_precision],
    'Rappel': [lr_recall, dt_recall, rf_recall, gb_recall],
    'F1-Score': [lr_f1, dt_f1, rf_f1, gb_f1],
    'Accuracy': [lr_accuracy, dt_accuracy, rf_accuracy, gb_accuracy],
    'AUC-ROC': [lr_auc, dt_auc, rf_auc, gb_auc]
})

print("\n" + comparaison.to_string(index=False))

# Meilleur modèle
meilleur_idx = comparaison['F1-Score'].idxmax()
meilleur_modele = comparaison.loc[meilleur_idx, 'Modèle']
meilleur_f1 = comparaison.loc[meilleur_idx, 'F1-Score']

print(f"\n   🏆 MEILLEUR MODÈLE : {meilleur_modele} (F1={meilleur_f1:.3f})")

# Sauvegarder comparaison
comparaison.to_csv('results/models/comparaison_modeles.csv', index=False)
print(f"\n   ✅ Comparaison sauvegardée : results/models/comparaison_modeles.csv")

# =============================================================================
# 8. VISUALISATIONS
# =============================================================================
print("\n📊 8. CRÉATION DES VISUALISATIONS...")

# Figure 1 : Comparaison des modèles
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Comparaison des Modèles Supervisés', fontsize=16, fontweight='bold')

# Graphique 1 : Barres comparatives
metrics = ['Précision', 'Rappel', 'F1-Score', 'Accuracy']
x = np.arange(len(comparaison))
width = 0.2

for i, metric in enumerate(metrics):
    axes[0, 0].bar(x + i*width, comparaison[metric], width, label=metric)

axes[0, 0].set_xlabel('Modèles')
axes[0, 0].set_ylabel('Score')
axes[0, 0].set_title('Métriques par Modèle')
axes[0, 0].set_xticks(x + width * 1.5)
axes[0, 0].set_xticklabels(['LR', 'DT', 'RF', 'GB'], rotation=0)
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3, axis='y')

# Graphique 2 : Feature importance (Random Forest)
top_10_features = feature_importance_rf.head(10)
axes[0, 1].barh(range(len(top_10_features)), top_10_features['importance'])
axes[0, 1].set_yticks(range(len(top_10_features)))
axes[0, 1].set_yticklabels(top_10_features['feature'])
axes[0, 1].set_xlabel('Importance')
axes[0, 1].set_title('Top 10 Features (Random Forest)')
axes[0, 1].grid(True, alpha=0.3, axis='x')
axes[0, 1].invert_yaxis()

# Graphique 3 : Matrice de confusion (meilleur modèle - Random Forest)
cm_rf = confusion_matrix(y_test, y_pred_rf)
sns.heatmap(cm_rf, annot=True, fmt='d', cmap='Blues', ax=axes[1, 0], cbar=False)
axes[1, 0].set_xlabel('Prédiction')
axes[1, 0].set_ylabel('Vérité')
axes[1, 0].set_title(f'Matrice de Confusion - {meilleur_modele}')
axes[1, 0].set_xticklabels(['Échec', 'Réussite'])
axes[1, 0].set_yticklabels(['Échec', 'Réussite'])

# Graphique 4 : Courbes ROC
fpr_lr, tpr_lr, _ = roc_curve(y_test, y_pred_proba_lr)
fpr_dt, tpr_dt, _ = roc_curve(y_test, y_pred_proba_dt)
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_pred_proba_rf)
fpr_gb, tpr_gb, _ = roc_curve(y_test, y_pred_proba_gb)

axes[1, 1].plot(fpr_lr, tpr_lr, label=f'LR (AUC={lr_auc:.3f})', linewidth=2)
axes[1, 1].plot(fpr_dt, tpr_dt, label=f'DT (AUC={dt_auc:.3f})', linewidth=2)
axes[1, 1].plot(fpr_rf, tpr_rf, label=f'RF (AUC={rf_auc:.3f})', linewidth=2)
axes[1, 1].plot(fpr_gb, tpr_gb, label=f'GB (AUC={gb_auc:.3f})', linewidth=2)
axes[1, 1].plot([0, 1], [0, 1], 'k--', label='Aléatoire')
axes[1, 1].set_xlabel('Taux de Faux Positifs')
axes[1, 1].set_ylabel('Taux de Vrais Positifs')
axes[1, 1].set_title('Courbes ROC')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/models/comparaison_modeles.png', dpi=150, bbox_inches='tight')
print("   ✅ Graphique sauvegardé : results/models/comparaison_modeles.png")

# Figure 2 : Arbre de décision visualisé
fig, ax = plt.subplots(figsize=(20, 10))
plot_tree(dt_model, feature_names=features_numeriques, class_names=['Échec', 'Réussite'],
          filled=True, rounded=True, fontsize=10, ax=ax)
plt.title('Visualisation de l\'Arbre de Décision', fontsize=16, fontweight='bold')
plt.savefig('results/models/arbre_decision.png', dpi=150, bbox_inches='tight')
print("   ✅ Arbre sauvegardé : results/models/arbre_decision.png")

plt.close('all')

# =============================================================================
# RÉCAPITULATIF
# =============================================================================
print("\n" + "=" * 80)
print("✅ MODÉLISATION SUPERVISÉE TERMINÉE AVEC SUCCÈS !")
print("=" * 80)
print("\n📁 Fichiers créés :")
print("   - results/models/comparaison_modeles.csv")
print("   - results/models/comparaison_modeles.png")
print("   - results/models/arbre_decision.png")
print(f"\n🏆 Meilleur modèle : {meilleur_modele}")
print(f"   - F1-Score : {meilleur_f1:.3f}")
print(f"   - Accuracy : {comparaison.loc[meilleur_idx, 'Accuracy']:.3f}")
print("\n🎯 Prochaine étape : Exécuter 04_clustering_pca.py")
print("=" * 80)