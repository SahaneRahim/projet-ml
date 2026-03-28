"""
Script 5 : Génération des Présences
- Présences corrélées avec les notes et profils
- Environ 40,000-50,000 lignes
"""

import pandas as pd
import numpy as np
import json
from tqdm import tqdm

np.random.seed(42)

print("=" * 60)
print("👥 GÉNÉRATION DES PRÉSENCES")
print("=" * 60)

# Charger les configurations
with open('data_generation/config/parametres.json', 'r', encoding='utf-8') as f:
    params = json.load(f)

# Charger les données
print("\n📂 Chargement des données...")
notes = pd.read_csv('data/raw/notes_etudiants.csv')
etudiants = pd.read_csv('data/raw/etudiants_base.csv')

# Ne garder que session normale
notes_normales = notes[notes['session'] == 'Normale'].copy()
print(f"   ✅ {len(notes_normales)} notes en session normale")

# ============================================================================
# FONCTION DE GÉNÉRATION
# ============================================================================

def generer_taux_presence(profil_nom, note_matiere):
    """Génère un taux de présence corrélé avec profil et note"""
    profil = params['profils_etudiants'][profil_nom]
    
    pres_min = profil['presence_min']
    pres_max = profil['presence_max']
    
    # Taux de base
    taux_base = np.random.uniform(pres_min, pres_max)
    
    # Corrélation avec note (r ≈ 0.6)
    correlation_factor = (note_matiere - 10) / 10
    ajustement = correlation_factor * 5 + np.random.normal(0, 3)
    
    taux_presence = taux_base + ajustement
    
    # Clamp entre 30% et 100%
    taux_presence = max(30, min(100, taux_presence))
    
    return round(taux_presence, 1)

# ============================================================================
# GÉNÉRATION DES PRÉSENCES
# ============================================================================
print("\n👥 Génération des présences...")

presences = []

for idx, row in tqdm(notes_normales.iterrows(), total=len(notes_normales), desc="Présences"):
    # Profil de l'étudiant
    etudiant = etudiants[etudiants['ID_etudiant'] == row['ID_etudiant']]
    
    if len(etudiant) == 0:
        continue
    
    profil = etudiant['profil'].values[0]
    
    # Générer taux de présence
    taux_presence = generer_taux_presence(profil, row['note'])
    
    # Nombre de séances (environ 30 séances par matière)
    nb_seances_total = np.random.randint(25, 35)
    nb_presences = int(nb_seances_total * taux_presence / 100)
    
    presences.append({
        'ID_etudiant': row['ID_etudiant'],
        'annee_academique': row['annee_academique'],
        'semestre': row['semestre'],
        'code_matiere': row['code_matiere'],
        'nom_matiere': row['nom_matiere'],
        'nb_presences': nb_presences,
        'nb_seances_total': nb_seances_total,
        'taux_presence': taux_presence
    })

# ============================================================================
# SAUVEGARDER
# ============================================================================
print("\n💾 Sauvegarde des présences...")
df_presences = pd.DataFrame(presences)
df_presences.to_csv('data/raw/presences.csv', index=False, encoding='utf-8')

print(f"   ✅ {len(df_presences):,} lignes de présences générées")

# ============================================================================
# STATISTIQUES
# ============================================================================
print("\n📊 Statistiques des présences:")

taux = df_presences['taux_presence']
print(f"   - Taux moyen: {taux.mean():.1f}%")
print(f"   - Médiane: {taux.median():.1f}%")
print(f"   - Min: {taux.min():.1f}%")
print(f"   - Max: {taux.max():.1f}%")

# Corrélation avec notes
notes_avec_pres = notes_normales.merge(
    df_presences[['ID_etudiant', 'code_matiere', 'taux_presence']],
    on=['ID_etudiant', 'code_matiere'],
    how='left'
)
correlation = notes_avec_pres[['note', 'taux_presence']].corr().iloc[0, 1]
print(f"\n   📈 Corrélation note/présence: {correlation:.3f}")

# ============================================================================
# RÉCAPITULATIF
# ============================================================================
print("\n" + "=" * 60)
print("✅ PRÉSENCES GÉNÉRÉES AVEC SUCCÈS !")
print("=" * 60)
print(f"\n📁 Fichier créé: data/raw/presences.csv")
print(f"📊 Total: {len(df_presences):,} lignes")
print("\n🎯 Prochaine étape: Exécuter script 6 (projets et stages)")
print("=" * 60)