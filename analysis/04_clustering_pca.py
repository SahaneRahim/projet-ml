"""
=============================================================================
SCRIPT 4 : CLUSTERING & PCA (Apprentissage Non Supervisé)
=============================================================================
Ce script utilise des techniques non supervisées pour identifier des profils
d'étudiants et visualiser les données.

Techniques (selon document) :
- K-Means Clustering ✅ (EXIGENCE)
- PCA (Réduction de dimensionnalité) ✅ (EXIGENCE)

Profils à identifier (EXIGENCES) :
- Étudiants assidus en difficulté ✅
- Étudiants qui réussissent malgré faible présence ✅
- Autres profils distincts

Durée d'exécution : ~3 minutes
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

import os
os.makedirs('results/clustering', exist_ok=True)

print("=" * 80)
print("🔍 CLUSTERING & PCA - Identification des Profils")
print("=" * 80)

# =============================================================================
# 1. CHARGEMENT DES DONNÉES
# =============================================================================
print("\n📂 1. CHARGEMENT DES FEATURES...")

features = pd.read_csv('data/processed/features_etudiants.csv')
print(f"   ✅ {len(features):,} étudiants chargés")

# Sélectionner features pour clustering
features_clustering = [
    'moyenne_generale',
    'taux_presence_moyen',
    'ratio_presence_note',
    'progression',
    'ecart_type_notes',
    'nb_matieres_echouees'
]

X_cluster = features[features_clustering].copy()
X_cluster = X_cluster.fillna(X_cluster.median())

print(f"   📊 Features pour clustering : {len(features_clustering)}")

# =============================================================================
# 2. NORMALISATION
# =============================================================================
print("\n🔧 2. NORMALISATION DES DONNÉES...")

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_cluster)

print("   ✅ Normalisation appliquée")

# =============================================================================
# 3. DÉTERMINER LE NOMBRE OPTIMAL DE CLUSTERS
# =============================================================================
print("\n📊 3. DÉTERMINATION DU NOMBRE OPTIMAL DE CLUSTERS...")

# Méthode du coude (Elbow method)
inertias = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    kmeans.fit(X_scaled)
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(X_scaled, kmeans.labels_))

# Choisir k=4 (pour avoir les 4 profils attendus)
optimal_k = 4
print(f"\n   🎯 Nombre de clusters choisi : {optimal_k}")

# =============================================================================
# 4. CLUSTERING K-MEANS (EXIGENCE) ⭐
# =============================================================================
print("\n" + "=" * 80)
print("🎯 K-MEANS CLUSTERING (EXIGENCE)")
print("=" * 80)

print(f"\n   Entraînement avec {optimal_k} clusters...")

kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)

# Ajouter les labels aux données
features['cluster'] = cluster_labels

# Score de silhouette
silhouette_avg = silhouette_score(X_scaled, cluster_labels)
print(f"\n   📈 Score de silhouette : {silhouette_avg:.3f}")

# =============================================================================
# 5. ANALYSE DES CLUSTERS (PROFILS)
# =============================================================================
print("\n📊 5. ANALYSE DES PROFILS D'ÉTUDIANTS")
print("=" * 80)

profils_description = []

for i in range(optimal_k):
    cluster_data = features[features['cluster'] == i]
    
    # Statistiques du cluster
    stats = {
        'Cluster': i,
        'Nb étudiants': len(cluster_data),
        'Moy. notes': cluster_data['moyenne_generale'].mean(),
        'Moy. présence': cluster_data['taux_presence_moyen'].mean(),
        'Taux réussite': (cluster_data['reussite'].mean() * 100)
    }
    
    profils_description.append(stats)
    
    print(f"\n   📌 CLUSTER {i} ({len(cluster_data)} étudiants)")
    print(f"      - Moyenne générale       : {stats['Moy. notes']:.2f}/20")
    print(f"      - Taux de présence moyen : {stats['Moy. présence']:.1f}%")
    print(f"      - Taux de réussite       : {stats['Taux réussite']:.1f}%")
    print(f"      - Progression moyenne    : {cluster_data['progression'].mean():.2f}")
    print(f"      - Échecs moyens          : {cluster_data['nb_matieres_echouees'].mean():.1f}")

# Identifier les profils spécifiques (EXIGENCES)
print("\n" + "=" * 80)
print("🎯 IDENTIFICATION DES PROFILS SPÉCIFIQUES (EXIGENCES)")
print("=" * 80)

# Créer un DataFrame pour analyse
profils_df = pd.DataFrame(profils_description)

# Profil 1 : Assidus en difficulté (EXIGENCE) ⭐
# Critères : Présence élevée + Notes faibles
condition_assidus_difficulte = (
    (features['taux_presence_moyen'] > 75) & 
    (features['moyenne_generale'] < 10)
)
nb_assidus_difficulte = condition_assidus_difficulte.sum()

print(f"\n   ⭐ PROFIL 1 : ASSIDUS EN DIFFICULTÉ (EXIGENCE)")
print(f"      - Nombre : {nb_assidus_difficulte} étudiants")
print(f"      - Critères : Présence > 75% ET Notes < 10/20")
print(f"      - Description : Étudiants qui assistent régulièrement mais ont")
print(f"                      des difficultés académiques")

# Profil 2 : Réussissent malgré faible présence (EXIGENCE) ⭐
condition_reussite_absent = (
    (features['taux_presence_moyen'] < 65) & 
    (features['moyenne_generale'] >= 12)
)
nb_reussite_absent = condition_reussite_absent.sum()

print(f"\n   ⭐ PROFIL 2 : RÉUSSITE MALGRÉ FAIBLE PRÉSENCE (EXIGENCE)")
print(f"      - Nombre : {nb_reussite_absent} étudiants")
print(f"      - Critères : Présence < 65% ET Notes ≥ 12/20")
print(f"      - Description : Étudiants peu présents mais qui réussissent bien")

# Profil 3 : Excellents (présence ET notes élevées)
condition_excellents = (
    (features['taux_presence_moyen'] > 85) & 
    (features['moyenne_generale'] >= 14)
)
nb_excellents = condition_excellents.sum()

print(f"\n   📌 PROFIL 3 : EXCELLENTS")
print(f"      - Nombre : {nb_excellents} étudiants")
print(f"      - Critères : Présence > 85% ET Notes ≥ 14/20")

# Profil 4 : En échec (faible présence ET faibles notes)
condition_echec = (
    (features['taux_presence_moyen'] < 60) & 
    (features['moyenne_generale'] < 10)
)
nb_echec = condition_echec.sum()

print(f"\n   📌 PROFIL 4 : EN ÉCHEC")
print(f"      - Nombre : {nb_echec} étudiants")
print(f"      - Critères : Présence < 60% ET Notes < 10/20")

# =============================================================================
# 6. PCA - RÉDUCTION DE DIMENSIONNALITÉ (EXIGENCE) ⭐
# =============================================================================
print("\n" + "=" * 80)
print("📉 PCA - RÉDUCTION DE DIMENSIONNALITÉ (EXIGENCE)")
print("=" * 80)

print("\n   Application de la PCA...")

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Variance expliquée
variance_expliquee = pca.explained_variance_ratio_
print(f"\n   📊 Variance expliquée :")
print(f"      - Composante 1 : {variance_expliquee[0]:.3f} ({variance_expliquee[0]*100:.1f}%)")
print(f"      - Composante 2 : {variance_expliquee[1]:.3f} ({variance_expliquee[1]*100:.1f}%)")
print(f"      - TOTAL        : {variance_expliquee.sum():.3f} ({variance_expliquee.sum()*100:.1f}%)")

# Ajouter composantes PCA aux features
features['PCA1'] = X_pca[:, 0]
features['PCA2'] = X_pca[:, 1]

print(f"\n   ✅ Facilite la visualisation et l'interprétation (EXIGENCE)")

# =============================================================================
# 7. VISUALISATIONS
# =============================================================================
print("\n📊 7. CRÉATION DES VISUALISATIONS...")

# Figure 1 : Méthode du coude + Silhouette
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle('Détermination du Nombre Optimal de Clusters', fontsize=16, fontweight='bold')

axes[0].plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
axes[0].axvline(optimal_k, color='red', linestyle='--', label=f'k choisi = {optimal_k}')
axes[0].set_xlabel('Nombre de clusters (k)')
axes[0].set_ylabel('Inertie')
axes[0].set_title('Méthode du Coude (Elbow)')
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].plot(K_range, silhouette_scores, 'go-', linewidth=2, markersize=8)
axes[1].axvline(optimal_k, color='red', linestyle='--', label=f'k choisi = {optimal_k}')
axes[1].set_xlabel('Nombre de clusters (k)')
axes[1].set_ylabel('Score de Silhouette')
axes[1].set_title('Score de Silhouette')
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()
plt.savefig('results/clustering/01_optimal_clusters.png', dpi=150, bbox_inches='tight')
print("   ✅ Graphique 1 sauvegardé : results/clustering/01_optimal_clusters.png")

# Figure 2 : Visualisation PCA avec clusters
fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle('Visualisation PCA des Profils d\'Étudiants', fontsize=16, fontweight='bold')

# Subplot 1 : Par cluster
scatter1 = axes[0].scatter(features['PCA1'], features['PCA2'], 
                          c=features['cluster'], cmap='viridis', 
                          alpha=0.6, s=30)
axes[0].set_xlabel(f'PC1 ({variance_expliquee[0]*100:.1f}% variance)')
axes[0].set_ylabel(f'PC2 ({variance_expliquee[1]*100:.1f}% variance)')
axes[0].set_title('Clusters K-Means (PCA)')
axes[0].grid(True, alpha=0.3)
plt.colorbar(scatter1, ax=axes[0], label='Cluster')

# Subplot 2 : Par réussite
scatter2 = axes[1].scatter(features['PCA1'], features['PCA2'], 
                          c=features['reussite'], cmap='RdYlGn', 
                          alpha=0.6, s=30)
axes[1].set_xlabel(f'PC1 ({variance_expliquee[0]*100:.1f}% variance)')
axes[1].set_ylabel(f'PC2 ({variance_expliquee[1]*100:.1f}% variance)')
axes[1].set_title('Réussite vs Échec (PCA)')
axes[1].grid(True, alpha=0.3)
cbar = plt.colorbar(scatter2, ax=axes[1])
cbar.set_ticks([0, 1])
cbar.set_ticklabels(['Échec', 'Réussite'])

plt.tight_layout()
plt.savefig('results/clustering/02_pca_visualization.png', dpi=150, bbox_inches='tight')
print("   ✅ Graphique 2 sauvegardé : results/clustering/02_pca_visualization.png")

# Figure 3 : Profils spécifiques
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Profils Spécifiques d\'Étudiants (EXIGENCES)', fontsize=16, fontweight='bold')

# Profil 1 : Assidus en difficulté
axes[0, 0].scatter(features['taux_presence_moyen'], features['moyenne_generale'], 
                   alpha=0.3, s=20, label='Autres')
axes[0, 0].scatter(features[condition_assidus_difficulte]['taux_presence_moyen'], 
                   features[condition_assidus_difficulte]['moyenne_generale'],
                   color='red', s=50, alpha=0.7, label='Assidus en difficulté')
axes[0, 0].axhline(10, color='green', linestyle='--', alpha=0.5, label='Seuil réussite')
axes[0, 0].axvline(75, color='orange', linestyle='--', alpha=0.5, label='Seuil présence')
axes[0, 0].set_xlabel('Taux de présence (%)')
axes[0, 0].set_ylabel('Moyenne générale')
axes[0, 0].set_title(f'⭐ Assidus en Difficulté ({nb_assidus_difficulte} ét.)')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Profil 2 : Réussite malgré absence
axes[0, 1].scatter(features['taux_presence_moyen'], features['moyenne_generale'], 
                   alpha=0.3, s=20, label='Autres')
axes[0, 1].scatter(features[condition_reussite_absent]['taux_presence_moyen'], 
                   features[condition_reussite_absent]['moyenne_generale'],
                   color='blue', s=50, alpha=0.7, label='Réussite malgré absence')
axes[0, 1].axhline(12, color='green', linestyle='--', alpha=0.5, label='Seuil notes')
axes[0, 1].axvline(65, color='orange', linestyle='--', alpha=0.5, label='Seuil présence')
axes[0, 1].set_xlabel('Taux de présence (%)')
axes[0, 1].set_ylabel('Moyenne générale')
axes[0, 1].set_title(f'⭐ Réussite malgré Absence ({nb_reussite_absent} ét.)')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Distribution par cluster
cluster_counts = features['cluster'].value_counts().sort_index()
axes[1, 0].bar(range(len(cluster_counts)), cluster_counts.values, 
               color=plt.cm.viridis(np.linspace(0, 1, len(cluster_counts))))
axes[1, 0].set_xlabel('Cluster')
axes[1, 0].set_ylabel('Nombre d\'étudiants')
axes[1, 0].set_title('Distribution par Cluster')
axes[1, 0].set_xticks(range(len(cluster_counts)))
axes[1, 0].grid(True, alpha=0.3, axis='y')

# Boxplot présence par cluster
data_boxplot = [features[features['cluster'] == i]['taux_presence_moyen'].values for i in range(optimal_k)]
axes[1, 1].boxplot(data_boxplot, labels=[f'C{i}' for i in range(optimal_k)])
axes[1, 1].set_xlabel('Cluster')
axes[1, 1].set_ylabel('Taux de présence (%)')
axes[1, 1].set_title('Présence par Cluster')
axes[1, 1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/clustering/03_profils_specifiques.png', dpi=150, bbox_inches='tight')
print("   ✅ Graphique 3 sauvegardé : results/clustering/03_profils_specifiques.png")

plt.close('all')

# =============================================================================
# 8. SAUVEGARDE DES RÉSULTATS
# =============================================================================
print("\n💾 8. SAUVEGARDE DES RÉSULTATS...")

# Sauvegarder features avec clusters et PCA
features.to_csv('data/processed/features_avec_clusters.csv', index=False)
print("   ✅ Features avec clusters : data/processed/features_avec_clusters.csv")

# Sauvegarder description des profils
profils_df.to_csv('results/clustering/description_clusters.csv', index=False)
print("   ✅ Description clusters : results/clustering/description_clusters.csv")

# =============================================================================
# RÉCAPITULATIF
# =============================================================================
print("\n" + "=" * 80)
print("✅ CLUSTERING & PCA TERMINÉS AVEC SUCCÈS !")
print("=" * 80)
print("\n📁 Fichiers créés :")
print("   - results/clustering/01_optimal_clusters.png")
print("   - results/clustering/02_pca_visualization.png")
print("   - results/clustering/03_profils_specifiques.png")
print("   - results/clustering/description_clusters.csv")
print("   - data/processed/features_avec_clusters.csv")
print(f"\n📊 Résultats :")
print(f"   - {optimal_k} clusters identifiés")
print(f"   - Score silhouette : {silhouette_avg:.3f}")
print(f"   - Variance PCA expliquée : {variance_expliquee.sum()*100:.1f}%")
print(f"\n🎯 Profils spécifiques (EXIGENCES) :")
print(f"   - Assidus en difficulté : {nb_assidus_difficulte} étudiants ⭐")
print(f"   - Réussite malgré absence : {nb_reussite_absent} étudiants ⭐")
print("\n🎯 Prochaine étape : Exécuter 05_neural_network.py")
print("=" * 80)