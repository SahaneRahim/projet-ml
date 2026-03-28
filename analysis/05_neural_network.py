"""
=============================================================================
SCRIPT 5 : RÉSEAU DE NEURONES (DEEP LEARNING)
=============================================================================
Ce script crée un réseau de neurones simple pour prédire la réussite.

Architecture (EXIGENCE) :
- Réseau simple ✅
- Comparaison avec modèles classiques ✅

Durée d'exécution : ~4 minutes
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# TensorFlow / Keras
try:
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers
    print(f"TensorFlow version: {tf.__version__}")
except ImportError:
    print("❌ TensorFlow non installé. Installation...")
    import subprocess
    subprocess.check_call(['pip', 'install', 'tensorflow'])
    import tensorflow as tf
    from tensorflow import keras
    from tensorflow.keras import layers

import os
os.makedirs('results/neural_network', exist_ok=True)

print("=" * 80)
print("🧠 RÉSEAU DE NEURONES - Deep Learning")
print("=" * 80)

# =============================================================================
# 1. CHARGEMENT DES DONNÉES
# =============================================================================
print("\n📂 1. CHARGEMENT DES FEATURES...")

features = pd.read_csv('data/processed/features_etudiants.csv')
print(f"   ✅ {len(features):,} étudiants chargés")

# Sélectionner features
features_nn = [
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

if 'moyenne_stages' in features.columns:
    features_nn.append('moyenne_stages')

X = features[features_nn].copy()
y = features['reussite'].copy()

# Gérer valeurs manquantes
X = X.fillna(X.median())

print(f"   📊 {len(features_nn)} features pour le réseau")

# =============================================================================
# 2. PRÉPARATION DES DONNÉES
# =============================================================================
print("\n🔧 2. PRÉPARATION DES DONNÉES...")

# Split train/test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"   - Entraînement : {len(X_train):,} échantillons")
print(f"   - Test         : {len(X_test):,} échantillons")

# Normalisation (IMPORTANT pour NN)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print(f"   ✅ Normalisation appliquée")

# =============================================================================
# 3. CONSTRUCTION DU RÉSEAU (EXIGENCE) ⭐
# =============================================================================
print("\n" + "=" * 80)
print("🏗️  CONSTRUCTION DU RÉSEAU DE NEURONES (EXIGENCE)")
print("=" * 80)

print("\n   Architecture du réseau :")

model = keras.Sequential([
    # Couche d'entrée
    layers.Input(shape=(X_train_scaled.shape[1],)),
    
    # Couche cachée 1
    layers.Dense(64, activation='relu', name='hidden_1'),
    layers.Dropout(0.3, name='dropout_1'),
    
    # Couche cachée 2
    layers.Dense(32, activation='relu', name='hidden_2'),
    layers.Dropout(0.2, name='dropout_2'),
    
    # Couche de sortie
    layers.Dense(1, activation='sigmoid', name='output')
])

print(f"      - Couche d'entrée  : {X_train_scaled.shape[1]} neurones")
print(f"      - Couche cachée 1  : 64 neurones (ReLU) + Dropout(0.3)")
print(f"      - Couche cachée 2  : 32 neurones (ReLU) + Dropout(0.2)")
print(f"      - Couche de sortie : 1 neurone (Sigmoid)")
print(f"\n   ✅ Réseau SIMPLE comme demandé (EXIGENCE)")

# Résumé du modèle
model.summary()

# =============================================================================
# 4. COMPILATION DU MODÈLE
# =============================================================================
print("\n⚙️  4. COMPILATION DU MODÈLE...")

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy', 
             keras.metrics.Precision(name='precision'),
             keras.metrics.Recall(name='recall')]
)

print("   ✅ Optimizer : Adam")
print("   ✅ Loss      : Binary Crossentropy")
print("   ✅ Metrics   : Accuracy, Precision, Recall")

# =============================================================================
# 5. ENTRAÎNEMENT
# =============================================================================
print("\n🎓 5. ENTRAÎNEMENT DU RÉSEAU...")

# Early stopping pour éviter overfitting
early_stop = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=15,
    restore_best_weights=True
)

print("\n   Début de l'entraînement...")
print("   (Cela peut prendre 2-3 minutes)")

history = model.fit(
    X_train_scaled, y_train,
    epochs=100,
    batch_size=32,
    validation_split=0.2,
    callbacks=[early_stop],
    verbose=1
)

print(f"\n   ✅ Entraînement terminé en {len(history.history['loss'])} époques")

# =============================================================================
# 6. ÉVALUATION SUR TEST
# =============================================================================
print("\n📊 6. ÉVALUATION SUR ENSEMBLE DE TEST...")

# Prédictions
y_pred_proba = model.predict(X_test_scaled, verbose=0)
y_pred = (y_pred_proba > 0.5).astype(int).flatten()

# Métriques
nn_accuracy = accuracy_score(y_test, y_pred)
nn_precision = precision_score(y_test, y_pred)
nn_recall = recall_score(y_test, y_pred)
nn_f1 = f1_score(y_test, y_pred)

print(f"\n   📈 MÉTRIQUES DU RÉSEAU DE NEURONES :")
print(f"      - Accuracy   : {nn_accuracy:.3f}")
print(f"      - Précision  : {nn_precision:.3f}")
print(f"      - Rappel     : {nn_recall:.3f}")
print(f"      - F1-Score   : {nn_f1:.3f}")

# =============================================================================
# 7. COMPARAISON AVEC MODÈLES CLASSIQUES (EXIGENCE) ⭐
# =============================================================================
print("\n" + "=" * 80)
print("📊 COMPARAISON AVEC MODÈLES CLASSIQUES (EXIGENCE)")
print("=" * 80)

# Charger résultats des modèles classiques
try:
    comparaison_classique = pd.read_csv('results/models/comparaison_modeles.csv')
    
    # Ajouter le réseau de neurones
    nn_row = pd.DataFrame({
        'Modèle': ['Réseau de Neurones ⭐'],
        'Précision': [nn_precision],
        'Rappel': [nn_recall],
        'F1-Score': [nn_f1],
        'Accuracy': [nn_accuracy],
        'AUC-ROC': [0.0]  # Placeholder
    })
    
    comparaison_complete = pd.concat([comparaison_classique, nn_row], ignore_index=True)
    
    print("\n" + comparaison_complete.to_string(index=False))
    
    # Trouver le meilleur
    meilleur_idx = comparaison_complete['F1-Score'].idxmax()
    meilleur_modele = comparaison_complete.loc[meilleur_idx, 'Modèle']
    meilleur_f1 = comparaison_complete.loc[meilleur_idx, 'F1-Score']
    
    print(f"\n   🏆 MEILLEUR MODÈLE GLOBAL : {meilleur_modele}")
    print(f"      F1-Score : {meilleur_f1:.3f}")
    
    # Sauvegarder comparaison complète
    comparaison_complete.to_csv('results/neural_network/comparaison_complete.csv', index=False)
    
except FileNotFoundError:
    print("\n   ⚠️  Fichier de comparaison non trouvé")
    print("   → Exécutez d'abord 03_models_supervised.py")

# =============================================================================
# 8. VISUALISATIONS
# =============================================================================
print("\n📊 8. CRÉATION DES VISUALISATIONS...")

# Figure 1 : Historique d'entraînement
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Entraînement du Réseau de Neurones', fontsize=16, fontweight='bold')

# Loss
axes[0, 0].plot(history.history['loss'], label='Train', linewidth=2)
axes[0, 0].plot(history.history['val_loss'], label='Validation', linewidth=2)
axes[0, 0].set_xlabel('Époque')
axes[0, 0].set_ylabel('Loss')
axes[0, 0].set_title('Évolution de la Loss')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Accuracy
axes[0, 1].plot(history.history['accuracy'], label='Train', linewidth=2)
axes[0, 1].plot(history.history['val_accuracy'], label='Validation', linewidth=2)
axes[0, 1].set_xlabel('Époque')
axes[0, 1].set_ylabel('Accuracy')
axes[0, 1].set_title('Évolution de l\'Accuracy')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Precision
axes[1, 0].plot(history.history['precision'], label='Train', linewidth=2)
axes[1, 0].plot(history.history['val_precision'], label='Validation', linewidth=2)
axes[1, 0].set_xlabel('Époque')
axes[1, 0].set_ylabel('Précision')
axes[1, 0].set_title('Évolution de la Précision')
axes[1, 0].legend()
axes[1, 0].grid(True, alpha=0.3)

# Recall
axes[1, 1].plot(history.history['recall'], label='Train', linewidth=2)
axes[1, 1].plot(history.history['val_recall'], label='Validation', linewidth=2)
axes[1, 1].set_xlabel('Époque')
axes[1, 1].set_ylabel('Rappel')
axes[1, 1].set_title('Évolution du Rappel')
axes[1, 1].legend()
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('results/neural_network/01_training_history.png', dpi=150, bbox_inches='tight')
print("   ✅ Graphique 1 : results/neural_network/01_training_history.png")

# Figure 2 : Matrice de confusion
fig, ax = plt.subplots(figsize=(8, 6))
cm = confusion_matrix(y_test, y_pred)

import seaborn as sns
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
ax.set_xlabel('Prédiction')
ax.set_ylabel('Vérité')
ax.set_title('Matrice de Confusion - Réseau de Neurones', fontsize=14, fontweight='bold')
ax.set_xticklabels(['Échec', 'Réussite'])
ax.set_yticklabels(['Échec', 'Réussite'])

plt.tight_layout()
plt.savefig('results/neural_network/02_confusion_matrix.png', dpi=150, bbox_inches='tight')
print("   ✅ Graphique 2 : results/neural_network/02_confusion_matrix.png")

# Figure 3 : Comparaison avec modèles classiques
if 'comparaison_complete' in locals():
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(comparaison_complete))
    width = 0.15
    
    ax.bar(x - 1.5*width, comparaison_complete['Précision'], width, label='Précision')
    ax.bar(x - 0.5*width, comparaison_complete['Rappel'], width, label='Rappel')
    ax.bar(x + 0.5*width, comparaison_complete['F1-Score'], width, label='F1-Score')
    ax.bar(x + 1.5*width, comparaison_complete['Accuracy'], width, label='Accuracy')
    
    ax.set_xlabel('Modèles')
    ax.set_ylabel('Score')
    ax.set_title('Comparaison : Réseau de Neurones vs Modèles Classiques', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['LR', 'DT', 'RF', 'GB', 'NN'], rotation=0)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig('results/neural_network/03_comparison.png', dpi=150, bbox_inches='tight')
    print("   ✅ Graphique 3 : results/neural_network/03_comparison.png")

plt.close('all')

# =============================================================================
# 9. SAUVEGARDE DU MODÈLE
# =============================================================================
print("\n💾 9. SAUVEGARDE DU MODÈLE...")

model.save('results/neural_network/model_nn.keras')
print("   ✅ Modèle sauvegardé : results/neural_network/model_nn.keras")

# =============================================================================
# RÉCAPITULATIF
# =============================================================================
print("\n" + "=" * 80)
print("✅ RÉSEAU DE NEURONES TERMINÉ AVEC SUCCÈS !")
print("=" * 80)
print("\n📁 Fichiers créés :")
print("   - results/neural_network/01_training_history.png")
print("   - results/neural_network/02_confusion_matrix.png")
print("   - results/neural_network/03_comparison.png")
print("   - results/neural_network/comparaison_complete.csv")
print("   - results/neural_network/model_nn.keras")
print(f"\n📊 Performance du réseau :")
print(f"   - Accuracy  : {nn_accuracy:.3f}")
print(f"   - Précision : {nn_precision:.3f}")
print(f"   - Rappel    : {nn_recall:.3f}")
print(f"   - F1-Score  : {nn_f1:.3f}")
print("\n🎯 Prochaine étape : Exécuter 06_visualizations.py")
print("=" * 80)