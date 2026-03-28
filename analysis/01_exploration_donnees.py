"""
=============================================================================
SCRIPT 1 : EXPLORATION DES DONNÉES
=============================================================================
Ce script charge toutes les données générées et fait une exploration complète.

Objectifs :
- Charger tous les fichiers CSV
- Afficher des statistiques descriptives
- Créer des visualisations exploratoires
- Identifier les valeurs aberrantes
- Comprendre la structure des données

Durée d'exécution : ~2 minutes
=============================================================================
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Configuration des graphiques
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

print("=" * 80)
print("📊 EXPLORATION DES DONNÉES ACADÉMIQUES - ENSPD")
print("=" * 80)

# Créer dossier pour les résultats
os.makedirs('data/processed', exist_ok=True)
os.makedirs('results/exploration', exist_ok=True)

# =============================================================================
# 1. CHARGEMENT DES DONNÉES
# =============================================================================
print("\n📂 1. CHARGEMENT DES DONNÉES...")

try:
    # Référentiels
    ref_filieres = pd.read_csv('data/raw/referentiel_filieres.csv')
    calendrier = pd.read_csv('data/raw/calendrier_academique.csv')
    criteres = pd.read_csv('data/raw/criteres_reussite.csv')
    
    # Données étudiants
    etudiants = pd.read_csv('data/raw/etudiants_base.csv')
    effectifs = pd.read_csv('data/raw/effectifs_etudiants.csv')
    
    # Syllabus
    syllabus = pd.read_csv('data/raw/syllabus_complet.csv')
    
    # Données académiques (LES PLUS IMPORTANTES)
    notes = pd.read_csv('data/raw/notes_etudiants.csv')
    presences = pd.read_csv('data/raw/presences.csv')
    
    # Projets et stages
    projets = pd.read_csv('data/raw/projets_tutores.csv')
    stages = pd.read_csv('data/raw/stages.csv')
    
    # Infrastructures
    salles = pd.read_csv('data/raw/infrastructures_salles.csv')
    equipements = pd.read_csv('data/raw/equipements_departements.csv')
    encadreurs = pd.read_csv('data/raw/encadreurs.csv')
    
    print("   ✅ Tous les fichiers chargés avec succès !")
    
except FileNotFoundError as e:
    print(f"   ❌ ERREUR : Fichier manquant - {e}")
    print("   → Assure-toi d'avoir exécuté tous les scripts de génération")
    exit(1)

# =============================================================================
# 2. VUE D'ENSEMBLE DES DONNÉES
# =============================================================================
print("\n📊 2. VUE D'ENSEMBLE DES DONNÉES")
print("-" * 80)

datasets = {
    'Référentiel filières': ref_filieres,
    'Calendrier académique': calendrier,
    'Critères de réussite': criteres,
    'Étudiants': etudiants,
    'Effectifs': effectifs,
    'Syllabus': syllabus,
    'Notes': notes,
    'Présences': presences,
    'Projets tutorés': projets,
    'Stages': stages,
    'Salles': salles,
    'Équipements': equipements,
    'Encadreurs': encadreurs
}

total_lignes = 0
for nom, df in datasets.items():
    nb_lignes = len(df)
    nb_colonnes = len(df.columns)
    total_lignes += nb_lignes
    print(f"   {nom:25s} : {nb_lignes:7,} lignes × {nb_colonnes:2} colonnes")

print(f"\n   {'TOTAL':25s} : {total_lignes:7,} lignes")

# =============================================================================
# 3. EXPLORATION DES ÉTUDIANTS
# =============================================================================
print("\n👥 3. ANALYSE DES ÉTUDIANTS")
print("-" * 80)

print(f"\n   Nombre total d'étudiants : {len(etudiants):,}")

print(f"\n   Répartition par cursus :")
for cursus in etudiants['cursus'].value_counts().items():
    print(f"      - {cursus[0]:20s} : {cursus[1]:4,} étudiants")

print(f"\n   Répartition par profil :")
for profil in etudiants['profil'].value_counts().items():
    pct = (profil[1] / len(etudiants)) * 100
    print(f"      - {profil[0]:20s} : {profil[1]:4,} étudiants ({pct:5.2f}%)")

print(f"\n   Top 5 filières les plus populaires :")
top_filieres = etudiants['code_filiere'].value_counts().head(5)
for filiere, count in top_filieres.items():
    print(f"      - {filiere:6s} : {count:3,} étudiants")

# =============================================================================
# 4. EXPLORATION DES NOTES
# =============================================================================
print("\n📝 4. ANALYSE DES NOTES")
print("-" * 80)

print(f"\n   Nombre total de notes : {len(notes):,}")

# Statistiques descriptives
notes_stats = notes['note'].describe()
print(f"\n   Statistiques des notes :")
print(f"      - Moyenne      : {notes_stats['mean']:.2f}/20")
print(f"      - Médiane      : {notes_stats['50%']:.2f}/20")
print(f"      - Écart-type   : {notes_stats['std']:.2f}")
print(f"      - Minimum      : {notes_stats['min']:.2f}/20")
print(f"      - Maximum      : {notes_stats['max']:.2f}/20")

# Taux de validation
nb_validees = len(notes[notes['validee'] == True])
taux_validation = (nb_validees / len(notes)) * 100
print(f"\n   Taux de validation : {taux_validation:.1f}%")

# Par session
print(f"\n   Répartition par session :")
for session in notes['session'].value_counts().items():
    pct = (session[1] / len(notes)) * 100
    print(f"      - {session[0]:12s} : {session[1]:7,} notes ({pct:5.2f}%)")

# =============================================================================
# 5. EXPLORATION DES PRÉSENCES
# =============================================================================
print("\n👥 5. ANALYSE DES PRÉSENCES")
print("-" * 80)

print(f"\n   Nombre de lignes de présence : {len(presences):,}")

pres_stats = presences['taux_presence'].describe()
print(f"\n   Statistiques des taux de présence :")
print(f"      - Moyenne      : {pres_stats['mean']:.1f}%")
print(f"      - Médiane      : {pres_stats['50%']:.1f}%")
print(f"      - Écart-type   : {pres_stats['std']:.1f}%")
print(f"      - Minimum      : {pres_stats['min']:.1f}%")
print(f"      - Maximum      : {pres_stats['max']:.1f}%")

# =============================================================================
# 6. CORRÉLATION PRÉSENCE/NOTES
# =============================================================================
print("\n🔗 6. CORRÉLATION PRÉSENCE/NOTES")
print("-" * 80)

# Fusionner notes et présences
notes_session_normale = notes[notes['session'] == 'Normale'].copy()
notes_avec_pres = notes_session_normale.merge(
    presences[['ID_etudiant', 'code_matiere', 'taux_presence']],
    on=['ID_etudiant', 'code_matiere'],
    how='left'
)

# Calculer corrélation
correlation = notes_avec_pres[['note', 'taux_presence']].corr().iloc[0, 1]
print(f"\n   Coefficient de corrélation : {correlation:.3f}")

if correlation > 0.5:
    print("   → Corrélation POSITIVE et FORTE ✅")
    print("   → Plus un étudiant est présent, meilleures sont ses notes")
elif correlation > 0.3:
    print("   → Corrélation POSITIVE et MODÉRÉE")
elif correlation > 0:
    print("   → Corrélation POSITIVE mais FAIBLE")
else:
    print("   → Corrélation NÉGATIVE ou NULLE")

# =============================================================================
# 7. PROJETS ET STAGES
# =============================================================================
print("\n📚 7. ANALYSE PROJETS ET STAGES")
print("-" * 80)

print(f"\n   Projets tutorés :")
print(f"      - Nombre total : {len(projets):,}")
print(f"      - Note moyenne : {projets['note_projet'].mean():.2f}/20")

print(f"\n   Stages :")
print(f"      - Nombre total : {len(stages):,}")
print(f"      - Note moyenne : {stages['note_stage'].mean():.2f}/20")

for type_stage in stages['type_stage'].unique():
    nb = len(stages[stages['type_stage'] == type_stage])
    moy = stages[stages['type_stage'] == type_stage]['note_stage'].mean()
    print(f"      - {type_stage:25s} : {nb:4,} ({moy:.2f}/20)")

# =============================================================================
# 8. VISUALISATIONS
# =============================================================================
print("\n📊 8. CRÉATION DES VISUALISATIONS...")

# Figure 1 : Distribution des notes
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Exploration des Données Académiques - ENSPD', fontsize=16, fontweight='bold')

# Histogramme des notes
axes[0, 0].hist(notes['note'], bins=40, edgecolor='black', alpha=0.7)
axes[0, 0].axvline(notes['note'].mean(), color='red', linestyle='--', linewidth=2, label=f'Moyenne: {notes["note"].mean():.2f}')
axes[0, 0].axvline(10, color='green', linestyle='--', linewidth=2, label='Seuil validation: 10')
axes[0, 0].set_xlabel('Note sur 20')
axes[0, 0].set_ylabel('Fréquence')
axes[0, 0].set_title('Distribution des Notes')
axes[0, 0].legend()
axes[0, 0].grid(True, alpha=0.3)

# Distribution des présences
axes[0, 1].hist(presences['taux_presence'], bins=30, edgecolor='black', alpha=0.7, color='orange')
axes[0, 1].axvline(presences['taux_presence'].mean(), color='red', linestyle='--', linewidth=2, label=f'Moyenne: {presences["taux_presence"].mean():.1f}%')
axes[0, 1].set_xlabel('Taux de présence (%)')
axes[0, 1].set_ylabel('Fréquence')
axes[0, 1].set_title('Distribution des Taux de Présence')
axes[0, 1].legend()
axes[0, 1].grid(True, alpha=0.3)

# Répartition par profil
profil_counts = etudiants['profil'].value_counts()
axes[1, 0].bar(range(len(profil_counts)), profil_counts.values, edgecolor='black')
axes[1, 0].set_xticks(range(len(profil_counts)))
axes[1, 0].set_xticklabels(profil_counts.index, rotation=45, ha='right')
axes[1, 0].set_ylabel('Nombre d\'étudiants')
axes[1, 0].set_title('Répartition des Étudiants par Profil')
axes[1, 0].grid(True, alpha=0.3, axis='y')

# Scatter plot présence vs notes
sample_data = notes_avec_pres.sample(min(5000, len(notes_avec_pres)))  # Échantillon pour performance
axes[1, 1].scatter(sample_data['taux_presence'], sample_data['note'], alpha=0.3, s=10)
axes[1, 1].set_xlabel('Taux de présence (%)')
axes[1, 1].set_ylabel('Note sur 20')
axes[1, 1].set_title(f'Corrélation Présence/Notes (r={correlation:.3f})')
axes[1, 1].grid(True, alpha=0.3)

# Ligne de tendance
z = np.polyfit(sample_data['taux_presence'].dropna(), sample_data['note'].dropna(), 1)
p = np.poly1d(z)
axes[1, 1].plot(sample_data['taux_presence'], p(sample_data['taux_presence']), "r--", linewidth=2, label='Tendance')
axes[1, 1].legend()

plt.tight_layout()
plt.savefig('results/exploration/01_vue_ensemble.png', dpi=150, bbox_inches='tight')
print("   ✅ Graphique 1 sauvegardé : results/exploration/01_vue_ensemble.png")

# Figure 2 : Boxplots par profil
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle('Analyse par Profil d\'Étudiant', fontsize=16, fontweight='bold')

# Notes par profil
notes_par_profil = notes.merge(etudiants[['ID_etudiant', 'profil']], on='ID_etudiant')
profils_ordre = ['excellent', 'bon', 'moyen', 'difficulte_assidu', 'reussite_absent', 'echec']
data_boxplot = [notes_par_profil[notes_par_profil['profil'] == p]['note'].values for p in profils_ordre if p in notes_par_profil['profil'].unique()]

axes[0].boxplot(data_boxplot, labels=[p for p in profils_ordre if p in notes_par_profil['profil'].unique()])
axes[0].set_xticklabels([p for p in profils_ordre if p in notes_par_profil['profil'].unique()], rotation=45, ha='right')
axes[0].set_ylabel('Note sur 20')
axes[0].set_title('Distribution des Notes par Profil')
axes[0].axhline(10, color='red', linestyle='--', alpha=0.5, label='Seuil 10/20')
axes[0].grid(True, alpha=0.3, axis='y')
axes[0].legend()

# Présences par profil
pres_par_profil = presences.merge(etudiants[['ID_etudiant', 'profil']], on='ID_etudiant')
data_boxplot_pres = [pres_par_profil[pres_par_profil['profil'] == p]['taux_presence'].values for p in profils_ordre if p in pres_par_profil['profil'].unique()]

axes[1].boxplot(data_boxplot_pres, labels=[p for p in profils_ordre if p in pres_par_profil['profil'].unique()])
axes[1].set_xticklabels([p for p in profils_ordre if p in pres_par_profil['profil'].unique()], rotation=45, ha='right')
axes[1].set_ylabel('Taux de présence (%)')
axes[1].set_title('Distribution des Présences par Profil')
axes[1].grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('results/exploration/02_analyse_profils.png', dpi=150, bbox_inches='tight')
print("   ✅ Graphique 2 sauvegardé : results/exploration/02_analyse_profils.png")

plt.close('all')

# =============================================================================
# 9. SAUVEGARDE DES STATISTIQUES
# =============================================================================
print("\n💾 9. SAUVEGARDE DES STATISTIQUES...")

stats_summary = {
    'Nombre étudiants': len(etudiants),
    'Nombre notes': len(notes),
    'Moyenne notes': notes['note'].mean(),
    'Médiane notes': notes['note'].median(),
    'Taux validation': taux_validation,
    'Moyenne présence': presences['taux_presence'].mean(),
    'Corrélation présence/notes': correlation,
    'Nombre projets': len(projets),
    'Nombre stages': len(stages)
}

stats_df = pd.DataFrame([stats_summary])
stats_df.to_csv('results/exploration/statistiques_globales.csv', index=False)
print("   ✅ Statistiques sauvegardées : results/exploration/statistiques_globales.csv")

# =============================================================================
# RÉCAPITULATIF
# =============================================================================
print("\n" + "=" * 80)
print("✅ EXPLORATION TERMINÉE AVEC SUCCÈS !")
print("=" * 80)
print("\n📁 Fichiers créés :")
print("   - results/exploration/01_vue_ensemble.png")
print("   - results/exploration/02_analyse_profils.png")
print("   - results/exploration/statistiques_globales.csv")
print("\n📊 Résumé :")
print(f"   - {len(etudiants):,} étudiants analysés")
print(f"   - {len(notes):,} notes explorées")
print(f"   - Corrélation présence/notes : {correlation:.3f}")
print("\n🎯 Prochaine étape : Exécuter 02_feature_engineering.py")
print("=" * 80)