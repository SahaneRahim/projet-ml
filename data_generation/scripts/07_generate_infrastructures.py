"""
Script 7 : Génération des Infrastructures et Encadreurs
- Salles de cours et laboratoires
- Équipements par département
- Encadreurs et enseignants
"""

import pandas as pd
import numpy as np
import json

np.random.seed(42)

print("=" * 60)
print("🏫 GÉNÉRATION DES INFRASTRUCTURES")
print("=" * 60)

# Charger les configurations
with open('data_generation/config/parametres.json', 'r', encoding='utf-8') as f:
    params = json.load(f)

ref_filieres = pd.read_csv('data/raw/referentiel_filieres.csv')

# ============================================================================
# 1. GÉNÉRATION DES SALLES
# ============================================================================
print("\n🏛️  1. Génération des salles...")

salles = []
id_salle = 1

# Amphis
nb_amphis = np.random.randint(
    params['infrastructures']['nb_amphis']['min'],
    params['infrastructures']['nb_amphis']['max']
)

for i in range(nb_amphis):
    capacite = np.random.randint(
        params['infrastructures']['capacite_amphi']['min'],
        params['infrastructures']['capacite_amphi']['max']
    )
    
    salles.append({
        'ID_salle': f'AMPHI_{i+1:02d}',
        'batiment': f'Bâtiment {np.random.choice(["A", "B", "C"])}',
        'type_salle': 'Amphi',
        'capacite': capacite,
        'equipements': 'Projecteur,Sono,Tableau,Micro',
        'disponibilite_hebdo_heures': np.random.randint(30, 40)
    })

# Salles de cours
nb_salles = np.random.randint(
    params['infrastructures']['nb_salles_cours']['min'],
    params['infrastructures']['nb_salles_cours']['max']
)

for i in range(nb_salles):
    capacite = np.random.randint(
        params['infrastructures']['capacite_salle_cours']['min'],
        params['infrastructures']['capacite_salle_cours']['max']
    )
    
    salles.append({
        'ID_salle': f'SALLE_{i+1:03d}',
        'batiment': f'Bâtiment {np.random.choice(["A", "B", "C", "D"])}',
        'type_salle': 'Salle cours',
        'capacite': capacite,
        'equipements': 'Projecteur,Tableau',
        'disponibilite_hebdo_heures': np.random.randint(35, 45)
    })

# Laboratoires par département
departements = {
    'GIT': ['Lab Réseaux', 'Lab Programmation', 'Lab Sécurité'],
    'GESI': ['Lab Électronique', 'Lab Automatisme', 'Lab Énergie'],
    'GCI': ['Lab Matériaux', 'Lab Géotechnique'],
    'GPR': ['Lab Chimie', 'Lab Procédés'],
    'GM': ['Atelier Mécanique', 'Lab Matériaux'],
    'GP': ['Lab Physique', 'Lab Instrumentation'],
    'GE': ['Lab Thermique', 'Lab Frigorifique'],
    'GAM': ['Atelier Auto', 'Lab Mécatronique'],
    'GMP': ['Lab Maritime', 'Atelier Naval'],
    'QHSEI': ['Lab Qualité', 'Lab Environnement']
}

for dept, labs in departements.items():
    for lab_name in labs:
        capacite = np.random.randint(
            params['infrastructures']['capacite_lab']['min'],
            params['infrastructures']['capacite_lab']['max']
        )
        
        salles.append({
            'ID_salle': f'LAB_{dept}_{len(salles):02d}',
            'batiment': f'Bâtiment {dept}',
            'type_salle': 'Laboratoire',
            'capacite': capacite,
            'equipements': f'{lab_name} - Équipements spécialisés',
            'disponibilite_hebdo_heures': np.random.randint(20, 30)
        })

df_salles = pd.DataFrame(salles)
df_salles.to_csv('data/raw/infrastructures_salles.csv', index=False, encoding='utf-8')
print(f"   ✅ {len(df_salles)} salles générées")

# ============================================================================
# 2. GÉNÉRATION DES ÉQUIPEMENTS
# ============================================================================
print("\n💻 2. Génération des équipements...")

equipements = []

equipements_par_dept = {
    'GIT': [
        ('Ordinateurs', 150, 800000),
        ('Serveurs', 8, 2500000),
        ('Switches réseau', 25, 350000),
        ('Routeurs', 20, 500000)
    ],
    'GESI': [
        ('Oscilloscopes', 30, 450000),
        ('Multimètres', 50, 50000),
        ('Alimentations', 40, 150000),
        ('Automates', 15, 800000)
    ],
    'GCI': [
        ('Théodolites', 10, 600000),
        ('Niveaux optiques', 15, 300000),
        ('Presses hydrauliques', 5, 1500000)
    ],
    'GPR': [
        ('Réacteurs chimiques', 8, 2000000),
        ('Spectromètres', 5, 3000000),
        ('Chromatographes', 6, 2500000)
    ],
    'GM': [
        ('Tours à métaux', 6, 3000000),
        ('Fraiseuses', 5, 3500000),
        ('Soudeuses', 10, 500000)
    ],
    'GP': [
        ('Microscopes', 20, 800000),
        ('Capteurs divers', 100, 50000),
        ('Équipement biomédical', 12, 1200000)
    ],
    'GE': [
        ('Pompes à chaleur', 5, 1500000),
        ('Systèmes frigorifiques', 8, 2000000),
        ('Chaudières', 4, 3000000)
    ],
    'GAM': [
        ('Simulateurs auto', 3, 5000000),
        ('Moteurs d\'étude', 15, 800000),
        ('Systèmes mécatroniques', 10, 1200000)
    ],
    'GMP': [
        ('Simulateurs navigation', 2, 8000000),
        ('Équipement marine', 20, 500000)
    ],
    'QHSEI': [
        ('Équipements sécurité', 50, 200000),
        ('Analyseurs environnement', 15, 800000)
    ]
}

for dept, equips in equipements_par_dept.items():
    for nom, quantite, valeur in equips:
        equipements.append({
            'departement': dept,
            'type_equipement': nom,
            'quantite': quantite,
            'etat': np.random.choice(['Bon', 'Moyen', 'Neuf'], p=[0.6, 0.3, 0.1]),
            'annee_acquisition': np.random.randint(2018, 2024),
            'valeur_unitaire_fcfa': valeur
        })

df_equipements = pd.DataFrame(equipements)
df_equipements.to_csv('data/raw/equipements_departements.csv', index=False, encoding='utf-8')
print(f"   ✅ {len(df_equipements)} types d'équipements générés")

# ============================================================================
# 3. GÉNÉRATION DES ENCADREURS
# ============================================================================
print("\n👨‍🏫 3. Génération des encadreurs...")

encadreurs = []
id_enc = 1

grades = ['Professeur', 'Maître de Conférences', 'Maître Assistant', 'Assistant']
heures_max = {
    'Professeur': 100,
    'Maître de Conférences': 120,
    'Maître Assistant': 140,
    'Assistant': 150
}

departements_codes = ref_filieres[ref_filieres['cursus'] == 'Ingénieur']['code_dept'].unique()

for code_dept in departements_codes:
    if code_dept == 'SCI':  # Skip Sciences Ingénieur aggregé
        continue
    
    # Nombre d'encadreurs par département (15-25)
    nb_encadreurs = np.random.randint(15, 26)
    
    for i in range(nb_encadreurs):
        grade = np.random.choice(grades, p=[0.15, 0.30, 0.35, 0.20])
        
        encadreurs.append({
            'ID_encadreur': f'ENC_{id_enc:04d}',
            'grade': grade,
            'departement': code_dept,
            'specialite': f'Spécialité {code_dept} {i+1}',
            'nb_heures_max_semestre': heures_max[grade],
            'nb_cours_enseignes': np.random.randint(2, 6)
        })
        id_enc += 1

df_encadreurs = pd.DataFrame(encadreurs)
df_encadreurs.to_csv('data/raw/encadreurs.csv', index=False, encoding='utf-8')
print(f"   ✅ {len(df_encadreurs)} encadreurs générés")

# ============================================================================
# STATISTIQUES
# ============================================================================
print("\n📊 Statistiques des infrastructures:")

print(f"\n   Salles:")
for type_salle in df_salles['type_salle'].unique():
    nb = len(df_salles[df_salles['type_salle'] == type_salle])
    capacite_moy = df_salles[df_salles['type_salle'] == type_salle]['capacite'].mean()
    print(f"   - {type_salle}: {nb} ({capacite_moy:.0f} places en moyenne)")

print(f"\n   Équipements:")
print(f"   - Types différents: {len(df_equipements)}")
print(f"   - Quantité totale: {df_equipements['quantite'].sum()}")

print(f"\n   Encadreurs:")
print(f"   - Total: {len(df_encadreurs)}")
for grade in df_encadreurs['grade'].unique():
    nb = len(df_encadreurs[df_encadreurs['grade'] == grade])
    print(f"   - {grade}: {nb}")

# ============================================================================
# RÉCAPITULATIF
# ============================================================================
print("\n" + "=" * 60)
print("✅ INFRASTRUCTURES GÉNÉRÉES AVEC SUCCÈS !")
print("=" * 60)
print(f"\n📁 Fichiers créés:")
print(f"   - infrastructures_salles.csv ({len(df_salles)} lignes)")
print(f"   - equipements_departements.csv ({len(df_equipements)} lignes)")
print(f"   - encadreurs.csv ({len(df_encadreurs)} lignes)")
print("\n🎉 TOUTES LES DONNÉES SONT GÉNÉRÉES !")
print("=" * 60)