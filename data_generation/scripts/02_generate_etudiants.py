"""
Script 2 : Génération des étudiants
- Création des cohortes d'étudiants (2019-2024)
- Attribution des profils
- Calcul des effectifs par niveau
"""

import pandas as pd
import numpy as np
import json
import os

np.random.seed(42)  # Pour reproductibilité

print("=" * 60)
print("👥 GÉNÉRATION DES ÉTUDIANTS")
print("=" * 60)

# Charger les configurations
with open('data_generation/config/parametres.json', 'r', encoding='utf-8') as f:
    params = json.load(f)

ref_filieres = pd.read_csv('data/raw/referentiel_filieres.csv')

# ============================================================================
# FONCTION: Attribuer les profils
# ============================================================================
def assign_profils(nb_etudiants):
    """Attribue des profils selon les proportions définies"""
    profils_config = params['profils_etudiants']
    profils = []
    
    for profil_nom, config in profils_config.items():
        nb = int(nb_etudiants * config['proportion'])
        profils.extend([profil_nom] * nb)
    
    # Compléter si nécessaire
    while len(profils) < nb_etudiants:
        profils.append('moyen')
    
    np.random.shuffle(profils)
    return profils[:nb_etudiants]

# ============================================================================
# 1. GÉNÉRATION DES COHORTES D'ÉTUDIANTS
# ============================================================================
print("\n📋 1. Génération des cohortes d'étudiants...")

all_etudiants = []
id_counter = 1

for annee in params['annees_academiques']:
    year = int(annee.split('-')[0])
    print(f"   Génération année {annee}...")
    
    for _, filiere in ref_filieres.iterrows():
        # Effectif initial niveau 1
        nb_etudiants_n1 = np.random.randint(
            params['effectifs']['niveau_1_min'],
            params['effectifs']['niveau_1_max']
        )
        
        # Attribuer profils
        profils = assign_profils(nb_etudiants_n1)
        
        # Générer les étudiants
        for i in range(nb_etudiants_n1):
            etudiant = {
                'ID_etudiant': f"ETU_{year}_{id_counter:04d}",
                'annee_entree': year,
                'cursus': filiere['cursus'],
                'departement': filiere['departement'],
                'code_dept': filiere['code_dept'],
                'filiere': filiere['filiere'],
                'code_filiere': filiere['code_filiere'],
                'profil': profils[i],
                'niveau_actuel': 1,
                'statut': 'Actif'
            }
            all_etudiants.append(etudiant)
            id_counter += 1

df_etudiants = pd.DataFrame(all_etudiants)
df_etudiants.to_csv('data/raw/etudiants_base.csv', index=False, encoding='utf-8')
print(f"   ✅ {len(df_etudiants)} étudiants générés")

# ============================================================================
# 2. STATISTIQUES PAR PROFIL
# ============================================================================
print("\n📊 2. Statistiques par profil:")
profil_counts = df_etudiants['profil'].value_counts()
for profil, count in profil_counts.items():
    pct = (count / len(df_etudiants)) * 100
    desc = params['profils_etudiants'][profil]['description']
    print(f"   - {profil:20s}: {count:4d} étudiants ({pct:5.2f}%) - {desc}")

# ============================================================================
# 3. GÉNÉRATION DES EFFECTIFS PAR NIVEAU
# ============================================================================
print("\n📈 3. Calcul des effectifs par niveau (avec attrition)...")

effectifs = []

for annee in params['annees_academiques']:
    year = int(annee.split('-')[0])
    
    for cursus_type in ['Ingénieur', 'Sciences Ingénieur']:
        max_niveau = 5 if cursus_type == 'Ingénieur' else 7
        
        for niveau in range(1, max_niveau + 1):
            # Filtrer étudiants de cette cohorte
            etudiants_cohorte = df_etudiants[
                (df_etudiants['annee_entree'] == year - (niveau - 1)) &
                (df_etudiants['cursus'] == cursus_type)
            ]
            
            if len(etudiants_cohorte) == 0:
                continue
            
            # Calculer taux de survie (attrition)
            taux_survie = 1.0
            if niveau > 1:
                for prev_niveau in range(1, niveau):
                    next_niveau = prev_niveau + 1
                    if next_niveau <= 5:  # Max niveau ingénieur
                        attrition_key = f'{prev_niveau}_vers_{next_niveau}'
                        if attrition_key in params['effectifs']['taux_attrition']:
                            taux_survie *= (1 - params['effectifs']['taux_attrition'][attrition_key])
            
            # Grouper par filière
            for code_filiere in etudiants_cohorte['code_filiere'].unique():
                nb_initial = len(etudiants_cohorte[etudiants_cohorte['code_filiere'] == code_filiere])
                nb_effectif = int(nb_initial * taux_survie)
                
                effectifs.append({
                    'annee_academique': annee,
                    'cursus': cursus_type,
                    'code_filiere': code_filiere,
                    'niveau': niveau,
                    'nb_etudiants_initial': nb_initial,
                    'taux_survie': round(taux_survie, 3),
                    'nb_etudiants_effectif': nb_effectif
                })

df_effectifs = pd.DataFrame(effectifs)
df_effectifs.to_csv('data/raw/effectifs_etudiants.csv', index=False)
print(f"   ✅ {len(df_effectifs)} lignes d'effectifs générées")

# ============================================================================
# 4. STATISTIQUES GLOBALES
# ============================================================================
print("\n📊 4. Statistiques globales:")
print(f"   - Cursus Ingénieur: {len(df_etudiants[df_etudiants['cursus']=='Ingénieur'])} étudiants")
print(f"   - Sciences Ingénieur: {len(df_etudiants[df_etudiants['cursus']=='Sciences Ingénieur'])} étudiants")
print(f"   - Nombre de filières: {df_etudiants['code_filiere'].nunique()}")
print(f"   - Années académiques: {len(params['annees_academiques'])}")

# ============================================================================
# RÉCAPITULATIF
# ============================================================================
print("\n" + "=" * 60)
print("✅ ÉTUDIANTS GÉNÉRÉS AVEC SUCCÈS !")
print("=" * 60)
print(f"\n📁 Fichiers créés:")
print(f"   - etudiants_base.csv ({len(df_etudiants)} étudiants)")
print(f"   - effectifs_etudiants.csv ({len(df_effectifs)} lignes)")
print("\n🎯 Prochaine étape: Exécuter script 3 (génération notes)")
print("=" * 60)