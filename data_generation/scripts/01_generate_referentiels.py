"""
Script 1 : Génération des référentiels de base
- Départements et filières
- Calendrier académique
- Critères de réussite
- Syllabus complet (toutes matières)
"""

import pandas as pd
import json
import os

# Créer le dossier data/raw s'il n'existe pas
os.makedirs('data/raw', exist_ok=True)

print("=" * 60)
print("🚀 GÉNÉRATION DES RÉFÉRENTIELS")
print("=" * 60)

# ============================================================================
# 1. RÉFÉRENTIEL DÉPARTEMENTS ET FILIÈRES
# ============================================================================
print("\n📋 1. Génération référentiel départements/filières...")

with open('data_generation/config/departements_filieres.json', 'r', encoding='utf-8') as f:
    config_filieres = json.load(f)

data_filieres = []

# Cursus Ingénieur
for dept in config_filieres['cursus_ingenieur']['departements']:
    for filiere in dept['filieres']:
        data_filieres.append({
            'cursus': 'Ingénieur',
            'departement': dept['nom'],
            'code_dept': dept['code'],
            'filiere': filiere['nom'],
            'code_filiere': filiere['code'],
            'duree_annees': 5,
            'nb_semestres': 10
        })

# Cursus Sciences de l'Ingénieur
for filiere in config_filieres['cursus_sciences_ingenieur']['filieres']:
    data_filieres.append({
        'cursus': 'Sciences Ingénieur',
        'departement': 'Sciences de l\'Ingénieur',
        'code_dept': 'SCI',
        'filiere': filiere['nom'],
        'code_filiere': filiere['code'],
        'duree_annees': 7,
        'nb_semestres': 14
    })

df_filieres = pd.DataFrame(data_filieres)
df_filieres.to_csv('data/raw/referentiel_filieres.csv', index=False, encoding='utf-8')
print(f"   ✅ {len(df_filieres)} filières créées")

# ============================================================================
# 2. CALENDRIER ACADÉMIQUE
# ============================================================================
print("\n📅 2. Génération calendrier académique...")

calendrier = []
annees = ["2019-2020", "2020-2021", "2021-2022", "2022-2023", "2023-2024"]

for annee in annees:
    year_debut = int(annee.split('-')[0])
    
    # SEMESTRE 1
    calendrier.append({
        'annee_academique': annee,
        'semestre': 1,
        'date_debut': f'{year_debut}-09-09',
        'date_fin': f'{year_debut+1}-02-28',
        'date_debut_examens': f'{year_debut}-12-16',
        'date_fin_examens': f'{year_debut}-12-23',
        'date_rattrapage_debut': f'{year_debut+1}-01-13',
        'date_rattrapage_fin': f'{year_debut+1}-01-17',
        'date_pause_debut': f'{year_debut}-12-21',
        'date_pause_fin': f'{year_debut+1}-01-04',
        'nb_semaines_cours': 14
    })
    
    # SEMESTRE 2
    calendrier.append({
        'annee_academique': annee,
        'semestre': 2,
        'date_debut': f'{year_debut+1}-02-27',
        'date_fin': f'{year_debut+1}-07-31',
        'date_debut_examens': f'{year_debut+1}-05-25',
        'date_fin_examens': f'{year_debut+1}-06-12',
        'date_rattrapage_debut': f'{year_debut+1}-06-15',
        'date_rattrapage_fin': f'{year_debut+1}-06-22',
        'date_pause_debut': f'{year_debut+1}-04-10',
        'date_pause_fin': f'{year_debut+1}-04-15',
        'nb_semaines_cours': 16
    })

df_calendrier = pd.DataFrame(calendrier)
df_calendrier.to_csv('data/raw/calendrier_academique.csv', index=False)
print(f"   ✅ {len(df_calendrier)} périodes académiques créées")

# ============================================================================
# 3. CRITÈRES DE RÉUSSITE
# ============================================================================
print("\n📊 3. Génération critères de réussite...")

criteres = []

# Cursus Ingénieur (5 niveaux)
for niveau in range(1, 6):
    criteres.append({
        'cursus': 'Ingénieur',
        'niveau': niveau,
        'moyenne_min_passage': 10.0,
        'nb_matieres_max_dettes': 2,
        'credits_min_valides': 25 if niveau == 1 else 28,
        'moyenne_min_diplomation': 10.0,
        'compensation_matieres': False
    })

# Cursus Sciences Ingénieur (7 niveaux)
for niveau in range(1, 8):
    criteres.append({
        'cursus': 'Sciences Ingénieur',
        'niveau': niveau,
        'moyenne_min_passage': 10.0,
        'nb_matieres_max_dettes': 2,
        'credits_min_valides': 27,
        'moyenne_min_diplomation': 10.0,
        'compensation_matieres': False
    })

df_criteres = pd.DataFrame(criteres)
df_criteres.to_csv('data/raw/criteres_reussite.csv', index=False)
print(f"   ✅ {len(df_criteres)} critères créés")

# ============================================================================
# 4. SYLLABUS SIMPLIFIÉ (STRUCTURE DE BASE)
# ============================================================================
print("\n📚 4. Génération syllabus de base...")

# Pour simplifier, je génère juste la structure
# Tu peux compléter avec les vraies matières après
syllabus = []

# Tronc commun Ingénieur S1-S4 (environ 50 matières)
# Tronc commun Sciences Ingénieur S1-S4 (environ 50 matières)
# Spécialités S5-S10 pour chaque département (environ 15 matières par semestre)

# Exemple : Tronc commun Ingénieur Semestre 1
tronc_commun_s1 = [
    ('EPDTCO1012', 'Algebre generale', 4),
    ('EPDTCO1211', 'Electrostatique-Magnetostatique', 4),
    ('EPDTCO1412', 'Droit et entreprise', 3),
    ('EPDTCO1212', 'Chimie pour ingenieur 1', 4),
    ('EPDTCO1312', 'Introduction a l\'algorithmique', 4),
    ('EPDTCO1513', 'Communication et medias', 2),
    ('EPDTCO1011', 'Analyse reelle 1', 4),
    ('EPDTCO1111', 'Mécanique du point', 4),
    ('EPDTCO1112', 'Optique géometrique', 3),
    ('EPDTCO1311', 'Géometrie descriptive', 3),
    ('EPDTCO1411', 'Ethique et morale', 2),
    ('EPDTCO1512', 'Langue française 1', 2),
    ('EPDTCO1511', 'Langue anglaise 1', 2)
]

for code, nom, credits in tronc_commun_s1:
    syllabus.append({
        'cursus': 'Ingénieur',
        'niveau': 1,
        'semestre': 1,
        'code_matiere': code,
        'nom_matiere': nom,
        'credits': credits,
        'type': 'Tronc Commun',
        'departement_specialise': 'NA',
        'heures_cm': 20,
        'heures_td': 15,
        'heures_tp': 10
    })

df_syllabus = pd.DataFrame(syllabus)
df_syllabus.to_csv('data/raw/syllabus_base.csv', index=False, encoding='utf-8')
print(f"   ✅ {len(df_syllabus)} matières de base créées")
print("   ⚠️  Note: Syllabus incomplet - à compléter avec script détaillé")

# ============================================================================
# RÉCAPITULATIF
# ============================================================================
print("\n" + "=" * 60)
print("✅ RÉFÉRENTIELS GÉNÉRÉS AVEC SUCCÈS !")
print("=" * 60)
print(f"\n📁 Fichiers créés dans data/raw/:")
print(f"   - referentiel_filieres.csv ({len(df_filieres)} lignes)")
print(f"   - calendrier_academique.csv ({len(df_calendrier)} lignes)")
print(f"   - criteres_reussite.csv ({len(df_criteres)} lignes)")
print(f"   - syllabus_base.csv ({len(df_syllabus)} lignes)")
print("\n🎯 Prochaine étape: Exécuter script 2 (génération étudiants)")
print("=" * 60)