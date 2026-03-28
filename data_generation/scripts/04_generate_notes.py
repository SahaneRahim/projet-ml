"""
Script 4 : Génération des Notes
- Notes session normale pour tous les étudiants
- Notes session rattrapage pour les échecs
- Environ 80,000-100,000 lignes
"""

import pandas as pd
import numpy as np
import json
from tqdm import tqdm

np.random.seed(42)

print("=" * 60)
print("📝 GÉNÉRATION DES NOTES (Processus long)")
print("=" * 60)

# Charger les configurations
with open('data_generation/config/parametres.json', 'r', encoding='utf-8') as f:
    params = json.load(f)

# Charger les données
print("\n📂 Chargement des données...")
etudiants = pd.read_csv('data/raw/etudiants_base.csv')
syllabus = pd.read_csv('data/raw/syllabus_complet.csv')
print(f"   ✅ {len(etudiants)} étudiants chargés")
print(f"   ✅ {len(syllabus)} matières chargées")

# ============================================================================
# FONCTIONS DE GÉNÉRATION
# ============================================================================

def generer_note_selon_profil(profil_nom, semestre_global, difficulte=1.0):
    """Génère une note selon le profil de l'étudiant"""
    profil = params['profils_etudiants'][profil_nom]
    
    note_min = profil['notes_min']
    note_max = profil['notes_max']
    
    # Moyenne du profil
    moyenne_profil = (note_min + note_max) / 2
    ecart_type = (note_max - note_min) / 4
    
    # Génération avec distribution normale
    note = np.random.normal(moyenne_profil, ecart_type)
    
    # Progression avec le temps
    if profil_nom in ['excellent', 'bon']:
        note += (semestre_global - 1) * 0.15
    elif profil_nom == 'difficulte_assidu':
        note += (semestre_global - 1) * 0.20
    elif profil_nom == 'echec':
        note -= (semestre_global - 1) * 0.10
    
    # Ajustement difficulté
    note = note / difficulte
    
    # Clamp entre 0 et 20
    note = max(0, min(20, note))
    
    # Arrondir à 0.5 près
    note = round(note * 2) / 2
    
    return note

def generer_note_rattrapage(note_initiale):
    """Génère une note de rattrapage"""
    if np.random.random() < 0.70:  # 70% amélioration
        amelioration = np.random.uniform(1, 3)
        note_ratt = min(20, note_initiale + amelioration)
    else:
        note_ratt = note_initiale + np.random.uniform(-0.5, 0.5)
    
    note_ratt = max(0, min(20, note_ratt))
    return round(note_ratt * 2) / 2

def determine_nb_semestres(profil, cursus):
    """Détermine combien de semestres un étudiant va faire"""
    max_sem = 10 if cursus == 'Ingénieur' else 14
    
    if profil in ['excellent', 'bon']:
        return max_sem
    elif profil == 'moyen':
        return max_sem if np.random.random() < 0.90 else np.random.randint(4, max_sem)
    elif profil == 'difficulte_assidu':
        return max_sem if np.random.random() < 0.75 else np.random.randint(4, max_sem)
    elif profil == 'reussite_absent':
        return max_sem if np.random.random() < 0.85 else np.random.randint(4, max_sem)
    else:  # echec
        return max_sem if np.random.random() < 0.30 else np.random.randint(2, 6)

def get_matieres_semestre(syllabus, cursus, niveau, semestre, code_dept):
    """Récupère les matières d'un semestre"""
    if niveau <= 2:
        # Tronc commun
        matieres = syllabus[
            (syllabus['cursus'] == cursus) &
            (syllabus['niveau'] == niveau) &
            (syllabus['semestre'] == semestre) &
            (syllabus['type'] == 'Tronc Commun')
        ]
    else:
        # Spécialité
        matieres = syllabus[
            (syllabus['cursus'] == cursus) &
            (syllabus['niveau'] == niveau) &
            (syllabus['semestre'] == semestre) &
            (syllabus['departement_specialise'] == code_dept)
        ]
    
    return matieres

# ============================================================================
# GÉNÉRATION DES NOTES
# ============================================================================
print("\n📝 Génération des notes (cela peut prendre 5-10 minutes)...")

all_notes = []
nb_etudiants_traites = 0

# Barre de progression
for idx, etudiant in tqdm(etudiants.iterrows(), total=len(etudiants), desc="Étudiants"):
    ID = etudiant['ID_etudiant']
    profil = etudiant['profil']
    cursus = etudiant['cursus']
    year_entree = etudiant['annee_entree']
    code_filiere = etudiant['code_filiere']
    code_dept = etudiant['code_dept']
    
    # Déterminer combien de semestres l'étudiant va faire
    nb_semestres = determine_nb_semestres(profil, cursus)
    
    # Générer notes pour chaque semestre
    for niveau in range(1, (nb_semestres // 2) + 1):
        annee_academique = f"{year_entree + niveau - 1}-{year_entree + niveau}"
        
        for sem_local in [1, 2]:
            semestre_global = (niveau - 1) * 2 + sem_local
            
            if semestre_global > nb_semestres:
                break
            
            # Récupérer les matières
            matieres_sem = get_matieres_semestre(
                syllabus, cursus, niveau, sem_local, code_dept
            )
            
            if len(matieres_sem) == 0:
                continue
            
            # Générer notes pour chaque matière
            for _, matiere in matieres_sem.iterrows():
                # Difficulté aléatoire
                difficulte = np.random.uniform(0.95, 1.15)
                
                # Note session normale
                note_normale = generer_note_selon_profil(
                    profil, semestre_global, difficulte
                )
                
                all_notes.append({
                    'ID_etudiant': ID,
                    'annee_academique': annee_academique,
                    'cursus': cursus,
                    'departement': etudiant['departement'],
                    'code_dept': code_dept,
                    'filiere': etudiant['filiere'],
                    'code_filiere': code_filiere,
                    'niveau': niveau,
                    'semestre': sem_local,
                    'code_matiere': matiere['code_matiere'],
                    'nom_matiere': matiere['nom_matiere'],
                    'credits': matiere['credits'],
                    'note': note_normale,
                    'session': 'Normale',
                    'validee': note_normale >= 10
                })
                
                # Si échec → rattrapage
                if note_normale < 10:
                    note_ratt = generer_note_rattrapage(note_normale)
                    
                    all_notes.append({
                        'ID_etudiant': ID,
                        'annee_academique': annee_academique,
                        'cursus': cursus,
                        'departement': etudiant['departement'],
                        'code_dept': code_dept,
                        'filiere': etudiant['filiere'],
                        'code_filiere': code_filiere,
                        'niveau': niveau,
                        'semestre': sem_local,
                        'code_matiere': matiere['code_matiere'],
                        'nom_matiere': matiere['nom_matiere'],
                        'credits': matiere['credits'],
                        'note': note_ratt,
                        'session': 'Rattrapage',
                        'validee': note_ratt >= 10
                    })
    
    nb_etudiants_traites += 1

# ============================================================================
# SAUVEGARDER
# ============================================================================
print("\n💾 Sauvegarde des notes...")
df_notes = pd.DataFrame(all_notes)
df_notes.to_csv('data/raw/notes_etudiants.csv', index=False, encoding='utf-8')

print(f"   ✅ {len(df_notes)} lignes de notes générées")

# ============================================================================
# STATISTIQUES
# ============================================================================
print("\n📊 Statistiques des notes:")

print(f"\n   Par session:")
for session in df_notes['session'].unique():
    nb = len(df_notes[df_notes['session'] == session])
    print(f"   - {session}: {nb:,} notes")

print(f"\n   Taux de validation:")
nb_validees = len(df_notes[df_notes['validee'] == True])
taux_validation = (nb_validees / len(df_notes)) * 100
print(f"   - Notes validées: {nb_validees:,} ({taux_validation:.1f}%)")

print(f"\n   Distribution des notes:")
notes = df_notes['note']
print(f"   - Moyenne: {notes.mean():.2f}/20")
print(f"   - Médiane: {notes.median():.2f}/20")
print(f"   - Min: {notes.min():.2f}/20")
print(f"   - Max: {notes.max():.2f}/20")

# ============================================================================
# RÉCAPITULATIF
# ============================================================================
print("\n" + "=" * 60)
print("✅ NOTES GÉNÉRÉES AVEC SUCCÈS !")
print("=" * 60)
print(f"\n📁 Fichier créé: data/raw/notes_etudiants.csv")
print(f"📊 Total: {len(df_notes):,} lignes de notes")
print(f"👥 Étudiants traités: {nb_etudiants_traites}")
print("\n🎯 Prochaine étape: Exécuter script 5 (génération présences)")
print("=" * 60)