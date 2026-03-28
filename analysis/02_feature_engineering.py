"""
=============================================================================
SCRIPT 2 : FEATURE ENGINEERING (VERSION CORRIGÉE)
=============================================================================
Ce script crée toutes les nouvelles variables (features) nécessaires pour 
le Machine Learning.

Features à créer (selon document) :
- ratio_presence_note ✅ (EXIGENCE)
- moyenne_filiere ✅ (EXIGENCE)
- progression, régularité, etc.

Durée d'exécution : ~3 minutes
=============================================================================
"""

import pandas as pd
import numpy as np
import os

print("=" * 80)
print("🔧 FEATURE ENGINEERING - Création des Variables")
print("=" * 80)

# Créer dossier pour résultats
os.makedirs('data/processed', exist_ok=True)
os.makedirs('results/features', exist_ok=True)

# =============================================================================
# 1. CHARGEMENT DES DONNÉES
# =============================================================================
print("\n📂 1. CHARGEMENT DES DONNÉES...")

etudiants = pd.read_csv('data/raw/etudiants_base.csv')
notes = pd.read_csv('data/raw/notes_etudiants.csv')
presences = pd.read_csv('data/raw/presences.csv')
projets = pd.read_csv('data/raw/projets_tutores.csv')
stages = pd.read_csv('data/raw/stages.csv')

print(f"   ✅ {len(etudiants):,} étudiants")
print(f"   ✅ {len(notes):,} notes")
print(f"   ✅ {len(presences):,} présences")

# =============================================================================
# 2. FEATURES PAR ÉTUDIANT
# =============================================================================
print("\n🔧 2. CRÉATION DES FEATURES PAR ÉTUDIANT...")

# On ne garde que les notes de session normale pour les calculs
notes_normales = notes[notes['session'] == 'Normale'].copy()

# Initialiser DataFrame des features
features_etudiants = etudiants[['ID_etudiant', 'cursus', 'departement', 'code_dept', 
                                  'filiere', 'code_filiere', 'profil']].copy()

print("\n   Calcul des moyennes...")

# -----------------------------------------------
# FEATURE 1 : Moyenne générale
# -----------------------------------------------
moyennes_generales = notes_normales.groupby('ID_etudiant')['note'].agg([
    ('moyenne_generale', 'mean'),
    ('note_min', 'min'),
    ('note_max', 'max')
]).reset_index()

features_etudiants = features_etudiants.merge(moyennes_generales, on='ID_etudiant', how='left')
print(f"   ✅ moyenne_generale (moyenne de toutes les notes)")

# -----------------------------------------------
# FEATURE 2 : Taux de présence moyen
# -----------------------------------------------
taux_presence_moy = presences.groupby('ID_etudiant')['taux_presence'].mean().reset_index()
taux_presence_moy.columns = ['ID_etudiant', 'taux_presence_moyen']

features_etudiants = features_etudiants.merge(taux_presence_moy, on='ID_etudiant', how='left')
print(f"   ✅ taux_presence_moyen")

# -----------------------------------------------
# FEATURE 3 : RATIO PRÉSENCE/NOTE (EXIGENCE DU DOCUMENT) ⭐
# -----------------------------------------------
# Fusionner notes et présences
notes_avec_pres = notes_normales.merge(
    presences[['ID_etudiant', 'code_matiere', 'taux_presence']],
    on=['ID_etudiant', 'code_matiere'],
    how='left'
)

# Calculer ratio pour chaque note
notes_avec_pres['ratio_pres_note'] = notes_avec_pres['taux_presence'] / notes_avec_pres['note']
notes_avec_pres['ratio_pres_note'] = notes_avec_pres['ratio_pres_note'].replace([np.inf, -np.inf], np.nan)

# Moyenne du ratio par étudiant
ratio_par_etudiant = notes_avec_pres.groupby('ID_etudiant')['ratio_pres_note'].mean().reset_index()
ratio_par_etudiant.columns = ['ID_etudiant', 'ratio_presence_note']

features_etudiants = features_etudiants.merge(ratio_par_etudiant, on='ID_etudiant', how='left')
print(f"   ✅ ratio_presence_note (EXIGENCE DU DOCUMENT) ⭐")

# -----------------------------------------------
# FEATURE 4 : MOYENNE PAR FILIÈRE (EXIGENCE DU DOCUMENT) ⭐
# -----------------------------------------------
print("\n   Calcul de la moyenne par filière...")

# Méthode CORRIGÉE : Calculer directement depuis features_etudiants
moyenne_par_filiere = features_etudiants.groupby('code_filiere')['moyenne_generale'].mean().reset_index()
moyenne_par_filiere.columns = ['code_filiere', 'moyenne_filiere']

# Ajouter aux features
features_etudiants = features_etudiants.merge(moyenne_par_filiere, on='code_filiere', how='left')
print(f"   ✅ moyenne_filiere (EXIGENCE DU DOCUMENT) ⭐")

# -----------------------------------------------
# FEATURE 5 : Progression (évolution des notes)
# -----------------------------------------------
print("\n   Calcul de la progression...")

# Notes par semestre
notes_par_sem = notes_normales.groupby(['ID_etudiant', 'semestre'])['note'].mean().reset_index()

# Calculer progression entre premier et dernier semestre
progression_list = []
for etudiant_id in notes_par_sem['ID_etudiant'].unique():
    notes_etud = notes_par_sem[notes_par_sem['ID_etudiant'] == etudiant_id].sort_values('semestre')
    
    if len(notes_etud) >= 2:
        premier_sem = notes_etud.iloc[0]['note']
        dernier_sem = notes_etud.iloc[-1]['note']
        progression = dernier_sem - premier_sem
    else:
        progression = 0
    
    progression_list.append({
        'ID_etudiant': etudiant_id,
        'progression': progression
    })

progression_df = pd.DataFrame(progression_list)
features_etudiants = features_etudiants.merge(progression_df, on='ID_etudiant', how='left')
print(f"   ✅ progression (évolution entre S1 et dernier semestre)")

# -----------------------------------------------
# FEATURE 6 : Régularité (écart-type des notes)
# -----------------------------------------------
regularite = notes_normales.groupby('ID_etudiant')['note'].std().reset_index()
regularite.columns = ['ID_etudiant', 'ecart_type_notes']

features_etudiants = features_etudiants.merge(regularite, on='ID_etudiant', how='left')
print(f"   ✅ ecart_type_notes (stabilité des performances)")

# -----------------------------------------------
# FEATURE 7 : Nombre de matières échouées
# -----------------------------------------------
nb_echecs = notes_normales[notes_normales['note'] < 10].groupby('ID_etudiant').size().reset_index()
nb_echecs.columns = ['ID_etudiant', 'nb_matieres_echouees']

features_etudiants = features_etudiants.merge(nb_echecs, on='ID_etudiant', how='left')
features_etudiants['nb_matieres_echouees'] = features_etudiants['nb_matieres_echouees'].fillna(0)
print(f"   ✅ nb_matieres_echouees")

# -----------------------------------------------
# FEATURE 8 : Nombre de projets réussis
# -----------------------------------------------
if len(projets) > 0:
    projets_reussis = projets[projets['note_projet'] >= 10].groupby('ID_etudiant').size().reset_index()
    projets_reussis.columns = ['ID_etudiant', 'nb_projets_reussis']
    
    features_etudiants = features_etudiants.merge(projets_reussis, on='ID_etudiant', how='left')
    features_etudiants['nb_projets_reussis'] = features_etudiants['nb_projets_reussis'].fillna(0)
    print(f"   ✅ nb_projets_reussis")

# -----------------------------------------------
# FEATURE 9 : Moyenne des stages
# -----------------------------------------------
if len(stages) > 0:
    moy_stages = stages.groupby('ID_etudiant')['note_stage'].mean().reset_index()
    moy_stages.columns = ['ID_etudiant', 'moyenne_stages']
    
    features_etudiants = features_etudiants.merge(moy_stages, on='ID_etudiant', how='left')
    print(f"   ✅ moyenne_stages")

# -----------------------------------------------
# FEATURE 10 : Tendance (amélioration ou dégradation)
# -----------------------------------------------
# Basée sur la progression
features_etudiants['tendance'] = features_etudiants['progression'].apply(
    lambda x: 'Amélioration' if x > 1 else ('Stable' if x > -1 else 'Dégradation')
)
print(f"   ✅ tendance (amélioration/stable/dégradation)")

# -----------------------------------------------
# FEATURE 11 : Variable cible - Réussite (pour ML)
# -----------------------------------------------
# Réussite = moyenne générale >= 10
features_etudiants['reussite'] = (features_etudiants['moyenne_generale'] >= 10).astype(int)
print(f"   ✅ reussite (variable cible pour ML)")

# -----------------------------------------------
# FEATURE 12 : Catégorie de réussite (multi-classe)
# -----------------------------------------------
def categoriser_reussite(moyenne):
    if pd.isna(moyenne):
        return 'Inconnu'
    elif moyenne >= 16:
        return 'Très Bien'
    elif moyenne >= 14:
        return 'Bien'
    elif moyenne >= 12:
        return 'Assez Bien'
    elif moyenne >= 10:
        return 'Passable'
    else:
        return 'Échec'

features_etudiants['categorie_reussite'] = features_etudiants['moyenne_generale'].apply(categoriser_reussite)
print(f"   ✅ categorie_reussite (classification multi-classe)")

# =============================================================================
# 3. FEATURES PAR DÉPARTEMENT
# =============================================================================
print("\n🔧 3. FEATURES PAR DÉPARTEMENT...")

# Moyenne par département
moyenne_par_dept = features_etudiants.groupby('code_dept')['moyenne_generale'].mean().reset_index()
moyenne_par_dept.columns = ['code_dept', 'moyenne_departement']

features_etudiants = features_etudiants.merge(moyenne_par_dept, on='code_dept', how='left')
print(f"   ✅ moyenne_departement")

# Taux de réussite par département
taux_reussite_dept = features_etudiants.groupby('code_dept')['reussite'].mean().reset_index()
taux_reussite_dept.columns = ['code_dept', 'taux_reussite_departement']
taux_reussite_dept['taux_reussite_departement'] = taux_reussite_dept['taux_reussite_departement'] * 100

features_etudiants = features_etudiants.merge(taux_reussite_dept, on='code_dept', how='left')
print(f"   ✅ taux_reussite_departement")

# =============================================================================
# 4. NETTOYAGE ET FINALISATION
# =============================================================================
print("\n🧹 4. NETTOYAGE DES DONNÉES...")

# Remplir les valeurs manquantes
features_etudiants['ratio_presence_note'] = features_etudiants['ratio_presence_note'].fillna(
    features_etudiants['ratio_presence_note'].median()
)
features_etudiants['ecart_type_notes'] = features_etudiants['ecart_type_notes'].fillna(0)
features_etudiants['progression'] = features_etudiants['progression'].fillna(0)

if 'moyenne_stages' in features_etudiants.columns:
    features_etudiants['moyenne_stages'] = features_etudiants['moyenne_stages'].fillna(
        features_etudiants['moyenne_stages'].mean()
    )

print("   ✅ Valeurs manquantes traitées")

# =============================================================================
# 5. SAUVEGARDE
# =============================================================================
print("\n💾 5. SAUVEGARDE DES FEATURES...")

# Sauvegarder le dataset complet avec features
features_etudiants.to_csv('data/processed/features_etudiants.csv', index=False, encoding='utf-8')
print(f"   ✅ Fichier sauvegardé : data/processed/features_etudiants.csv")
print(f"   📊 {len(features_etudiants)} étudiants × {len(features_etudiants.columns)} features")

# =============================================================================
# 6. RÉSUMÉ DES FEATURES
# =============================================================================
print("\n📊 6. RÉSUMÉ DES FEATURES CRÉÉES")
print("-" * 80)

features_list = [
    ('moyenne_generale', 'Moyenne de toutes les notes'),
    ('note_min', 'Note minimale'),
    ('note_max', 'Note maximale'),
    ('taux_presence_moyen', 'Taux de présence moyen'),
    ('ratio_presence_note', '⭐ EXIGENCE : Ratio présence/note'),
    ('moyenne_filiere', '⭐ EXIGENCE : Moyenne de la filière'),
    ('progression', 'Évolution S1 → dernier semestre'),
    ('ecart_type_notes', 'Stabilité des performances'),
    ('nb_matieres_echouees', 'Nombre de matières <10'),
    ('nb_projets_reussis', 'Nombre de projets ≥10'),
    ('moyenne_stages', 'Moyenne des stages'),
    ('tendance', 'Amélioration/Stable/Dégradation'),
    ('reussite', '🎯 VARIABLE CIBLE (binaire)'),
    ('categorie_reussite', 'Classification multi-classe'),
    ('moyenne_departement', 'Moyenne du département'),
    ('taux_reussite_departement', 'Taux de réussite du département')
]

print(f"\n   Nombre total de features : {len(features_list)}")
print(f"\n   Liste des features :")
for i, (nom, desc) in enumerate(features_list, 1):
    print(f"      {i:2d}. {nom:30s} - {desc}")

# =============================================================================
# 7. STATISTIQUES DES FEATURES
# =============================================================================
print("\n📈 7. STATISTIQUES DES FEATURES PRINCIPALES")
print("-" * 80)

stats_features = {
    'moyenne_generale': features_etudiants['moyenne_generale'],
    'taux_presence_moyen': features_etudiants['taux_presence_moyen'],
    'ratio_presence_note': features_etudiants['ratio_presence_note'],
    'progression': features_etudiants['progression']
}

for nom, serie in stats_features.items():
    if serie.notna().sum() > 0:
        print(f"\n   {nom}:")
        print(f"      - Moyenne : {serie.mean():.2f}")
        print(f"      - Médiane : {serie.median():.2f}")
        print(f"      - Min     : {serie.min():.2f}")
        print(f"      - Max     : {serie.max():.2f}")

# Répartition de la variable cible
print(f"\n   Variable cible - Réussite:")
reussite_counts = features_etudiants['reussite'].value_counts()
for val, count in reussite_counts.items():
    pct = (count / len(features_etudiants)) * 100
    label = "✅ Réussite" if val == 1 else "❌ Échec"
    print(f"      - {label:15s} : {count:4,} étudiants ({pct:5.2f}%)")

# Répartition par catégorie
print(f"\n   Catégories de réussite:")
cat_counts = features_etudiants['categorie_reussite'].value_counts()
for cat, count in cat_counts.items():
    pct = (count / len(features_etudiants)) * 100
    print(f"      - {cat:15s} : {count:4,} étudiants ({pct:5.2f}%)")

# =============================================================================
# RÉCAPITULATIF
# =============================================================================
print("\n" + "=" * 80)
print("✅ FEATURE ENGINEERING TERMINÉ AVEC SUCCÈS !")
print("=" * 80)
print("\n📁 Fichier créé :")
print("   - data/processed/features_etudiants.csv")
print(f"\n📊 Dataset final :")
print(f"   - {len(features_etudiants):,} étudiants")
print(f"   - {len(features_etudiants.columns)} features")
print(f"   - Variable cible : 'reussite' (binaire)")
print("\n🎯 Prochaine étape : Exécuter 03_models_supervised.py")
print("=" * 80)