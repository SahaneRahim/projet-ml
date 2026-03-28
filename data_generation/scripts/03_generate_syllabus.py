"""
Script 3 : Génération du Syllabus Complet
- Tronc commun Ingénieur (S1-S4)
- Tronc commun Sciences Ingénieur (S1-S4)
- Spécialités pour toutes les filières (S5-S10)
"""

import pandas as pd
import numpy as np
import json

np.random.seed(42)

print("=" * 60)
print("📚 GÉNÉRATION DU SYLLABUS COMPLET")
print("=" * 60)

# ============================================================================
# TRONC COMMUN INGÉNIEUR S1-S4
# ============================================================================
print("\n📖 1. Génération tronc commun Ingénieur...")

tronc_commun_ing = []

# S1 - Tronc commun Ingénieur
s1_matieres = [
    ('EPDTCO1012', 'Algebre generale', 4),
    ('EPDTCO1211', 'Electrostatique-Magnetostatique', 4),
    ('EPDTCO1412', 'Droit et entreprise', 3),
    ('EPDTCO1212', 'Chimie pour ingenieur 1', 4),
    ('EPDTCO1312', 'Introduction a l\'algorithmique', 4),
    ('EPDTCO1513', 'Communication et medias', 2),
    ('EPDTCO1011', 'Analyse reelle 1', 4),
    ('EPDTCO1111', 'Mécanique du point', 4),
    ('EPDTCO1112', 'Optique géometrique et ondulatoire', 3),
    ('EPDTCO1311', 'Géometrie descriptive', 3),
    ('EPDTCO1411', 'Ethique et morale', 2),
    ('EPDTCO1512', 'Langue française 1', 2),
    ('EPDTCO1511', 'Langue anglaise 1', 2)
]

for code, nom, credits in s1_matieres:
    tronc_commun_ing.append({
        'cursus': 'Ingénieur',
        'niveau': 1,
        'semestre': 1,
        'code_matiere': code,
        'nom_matiere': nom,
        'credits': credits,
        'type': 'Tronc Commun',
        'departement_specialise': 'NA'
    })

# S2 - Tronc commun Ingénieur
s2_matieres = [
    ('EPDTCO1421', 'Travaux pratique 1', 3),
    ('EPDTCO1221', 'Chimie pour ingenieur 2', 4),
    ('EPDTCO1321', 'Matériaux 1', 4),
    ('EPDTCO1222', 'Electrocinetique', 4),
    ('EPDTCO1021', 'Analyse reelle 2', 4),
    ('EPDTCO1121', 'Probabilites et statistique', 4),
    ('EPDTCO1323', 'Initiation fabrication', 3),
    ('EPDTCO1521', 'Economie generale', 2),
    ('EPDTCO1122', 'Introduction programmation', 4),
    ('EPDTCO1322', 'Mécanique appliquée', 4),
    ('EPDTCO1422', 'Dessin technique', 3),
    ('EPDTCO1522', 'Education civique', 2),
    ('EPDTCO1022', 'Algebre lineaire', 4)
]

for code, nom, credits in s2_matieres:
    tronc_commun_ing.append({
        'cursus': 'Ingénieur',
        'niveau': 1,
        'semestre': 2,
        'code_matiere': code,
        'nom_matiere': nom,
        'credits': credits,
        'type': 'Tronc Commun',
        'departement_specialise': 'NA'
    })

# S3 - Tronc commun Ingénieur
s3_matieres = [
    ('EPDESB2532', 'Education civique et sportive', 2),
    ('EPDESB2332', 'Matériaux 2', 4),
    ('EPDESB2432', 'Bases de Données', 4),
    ('EPDESB2232', 'Electromagnétisme', 4),
    ('EPDESB2131', 'Mécanique du solide', 4),
    ('EPDESB2433', 'Analyse des Données', 3),
    ('EPDESB2431', 'Techniques de Programmation', 4),
    ('EPDESB2132', 'Thermodynamiques', 4),
    ('EPDESB2531', 'Sociologie et innovation', 2),
    ('EPDESB2032', 'Algèbre Linéaire 2', 4),
    ('EPDESB2031', 'Séries', 3),
    ('EPDESB2231', 'Chimie pour Ingénieur 2', 4),
    ('EPDESB2331', 'DAO', 3)
]

for code, nom, credits in s3_matieres:
    tronc_commun_ing.append({
        'cursus': 'Ingénieur',
        'niveau': 2,
        'semestre': 3,
        'code_matiere': code,
        'nom_matiere': nom,
        'credits': credits,
        'type': 'Tronc Commun',
        'departement_specialise': 'NA'
    })

# S4 - Tronc commun Ingénieur
s4_matieres = [
    ('EPDESB2441', 'Travaux Pratique', 3),
    ('EPDESB2241', 'Outils Calcul Scientifique', 3),
    ('EPDESB2142', 'Électronique de base', 4),
    ('EPDESB2442', 'Projet Tutoré', 4),
    ('EPDESB2041', 'Fonctions plusieurs variables', 4),
    ('EPDESB2141', 'Mécanique vibratoire', 3),
    ('EPDESB2343', 'Langue française 2', 2),
    ('EPDESB2342', 'Langue anglaise 2', 2),
    ('EPDESB2341', 'Comptabilité gestion', 3),
    ('EPDESB2042', 'Algèbre multilinéaire', 4),
    ('EPDESB2242', 'Fabrication multi-technique', 3)
]

for code, nom, credits in s4_matieres:
    tronc_commun_ing.append({
        'cursus': 'Ingénieur',
        'niveau': 2,
        'semestre': 4,
        'code_matiere': code,
        'nom_matiere': nom,
        'credits': credits,
        'type': 'Tronc Commun',
        'departement_specialise': 'NA'
    })

print(f"   ✅ {len(tronc_commun_ing)} matières tronc commun Ingénieur")

# ============================================================================
# TRONC COMMUN SCIENCES INGÉNIEUR S1-S4
# ============================================================================
print("\n📖 2. Génération tronc commun Sciences Ingénieur...")

tronc_commun_sci = []

# On réutilise les mêmes matières mais pour Sciences Ingénieur
for matiere in tronc_commun_ing:
    mat_sci = matiere.copy()
    mat_sci['cursus'] = 'Sciences Ingénieur'
    tronc_commun_sci.append(mat_sci)

print(f"   ✅ {len(tronc_commun_sci)} matières tronc commun Sciences Ingénieur")

# ============================================================================
# SPÉCIALITÉS S5-S10 (Génération automatique pour tous les départements)
# ============================================================================
print("\n📖 3. Génération spécialités par département...")

specialites = []

# Départements et leurs codes
departements = {
    'GIT': 'Génie Informatique & Télécommunications',
    'GESI': 'Génie Électrique et Systèmes Intelligents',
    'QHSEI': 'Génie QHSE',
    'GAM': 'Génie Automobile et Mécatronique',
    'GMP': 'Génie Maritime et Portuaire',
    'GPR': 'Génie des Procédés',
    'GE': 'Génie Énergétique',
    'GM': 'Génie Mécanique',
    'GP': 'Génie Physique',
    'GCI': 'Génie Civil'
}

# Générer des matières types pour chaque département
matieres_types = [
    'Fondamentaux', 'Technologie avancée', 'Systèmes',
    'Projet professionnel', 'Instrumentation', 'Gestion',
    'Normes et standards', 'Pratique professionnelle',
    'Innovation', 'Maintenance', 'Optimisation',
    'Simulation', 'Contrôle qualité'
]

compteur = 1
for code_dept, nom_dept in departements.items():
    for niveau in range(3, 6):  # Niveaux 3, 4, 5 (S5-S10)
        for sem_local in [1, 2]:  # Semestres 1 et 2
            semestre_global = (niveau - 1) * 2 + sem_local
            
            # 10-12 matières par semestre
            nb_matieres = np.random.randint(10, 13)
            
            for i in range(nb_matieres):
                credits = np.random.choice([2, 3, 4], p=[0.2, 0.3, 0.5])
                
                matiere_nom = np.random.choice(matieres_types)
                
                specialites.append({
                    'cursus': 'Ingénieur',
                    'niveau': niveau,
                    'semestre': sem_local,
                    'code_matiere': f'{code_dept}{niveau}{sem_local}{i+1:02d}',
                    'nom_matiere': f'{matiere_nom} {code_dept} {i+1}',
                    'credits': credits,
                    'type': 'Spécialité',
                    'departement_specialise': code_dept
                })
                compteur += 1

print(f"   ✅ {len(specialites)} matières de spécialité générées")

# ============================================================================
# FUSIONNER TOUT
# ============================================================================
print("\n📊 4. Fusion de tous les syllabus...")

all_syllabus = tronc_commun_ing + tronc_commun_sci + specialites

df_syllabus = pd.DataFrame(all_syllabus)
df_syllabus.to_csv('data/raw/syllabus_complet.csv', index=False, encoding='utf-8')

print(f"   ✅ Syllabus complet créé: {len(df_syllabus)} matières")

# ============================================================================
# STATISTIQUES
# ============================================================================
print("\n📈 5. Statistiques du syllabus:")

print(f"\n   Répartition par cursus:")
for cursus in df_syllabus['cursus'].unique():
    nb = len(df_syllabus[df_syllabus['cursus'] == cursus])
    print(f"   - {cursus}: {nb} matières")

print(f"\n   Répartition par niveau:")
for niveau in sorted(df_syllabus['niveau'].unique()):
    nb = len(df_syllabus[df_syllabus['niveau'] == niveau])
    print(f"   - Niveau {niveau}: {nb} matières")

print(f"\n   Répartition par type:")
for type_mat in df_syllabus['type'].unique():
    nb = len(df_syllabus[df_syllabus['type'] == type_mat])
    print(f"   - {type_mat}: {nb} matières")

# ============================================================================
# RÉCAPITULATIF
# ============================================================================
print("\n" + "=" * 60)
print("✅ SYLLABUS COMPLET GÉNÉRÉ AVEC SUCCÈS !")
print("=" * 60)
print(f"\n📁 Fichier créé: data/raw/syllabus_complet.csv")
print(f"📊 Total: {len(df_syllabus)} matières")
print("\n🎯 Prochaine étape: Exécuter script 4 (génération notes)")
print("=" * 60)