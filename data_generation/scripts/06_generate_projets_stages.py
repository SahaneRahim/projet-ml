"""
Script 6 : Génération des Projets et Stages
- Projets tutorés (niveaux 2 et 3)
- Stages (ouvrier, agent de maîtrise, pré-ingénieur)
"""

import pandas as pd
import numpy as np
import json

np.random.seed(42)

print("=" * 60)
print("📚 GÉNÉRATION DES PROJETS ET STAGES")
print("=" * 60)

# Charger les configurations
with open('data_generation/config/parametres.json', 'r', encoding='utf-8') as f:
    params = json.load(f)

# Charger les données
print("\n📂 Chargement des données...")
etudiants = pd.read_csv('data/raw/etudiants_base.csv')
notes = pd.read_csv('data/raw/notes_etudiants.csv')
print(f"   ✅ {len(etudiants)} étudiants chargés")

# ============================================================================
# GÉNÉRATION DES PROJETS TUTORÉS
# ============================================================================
print("\n📚 1. Génération des projets tutorés...")

projets = []

entreprises = [
    'SONARA', 'ALUCAM', 'ENEO', 'CAMTEL', 'CAMWATER',
    'Orange Cameroun', 'MTN', 'Société A', 'Société B',
    'Entreprise X', 'Entreprise Y', 'Groupe Z', 'Cabinet ABC'
]

titres_projets = {
    'GIT': [
        'Application mobile gestion stock',
        'Système réservation en ligne',
        'Plateforme e-learning',
        'Gestion bibliothèque',
        'Site web e-commerce'
    ],
    'GESI': [
        'Système contrôle automatisé',
        'Dispositif mesure énergie',
        'Régulation température',
        'Automatisation process',
        'Commande moteur'
    ],
    'GCI': [
        'Conception bâtiment R+3',
        'Étude stabilité ouvrage',
        'Dimensionnement pont',
        'Étude sol fondations',
        'Plan d\'assainissement'
    ]
}

for _, etudiant in etudiants.iterrows():
    profil = etudiant['profil']
    profil_config = params['profils_etudiants'][profil]
    ID = etudiant['ID_etudiant']
    year_entree = etudiant['annee_entree']
    code_dept = etudiant['code_dept']
    
    # Projet niveau 2 (S4)
    if profil != 'echec':
        annee_projet = f"{year_entree + 1}-{year_entree + 2}"
        
        # Note du projet corrélée avec moyenne S3
        notes_s3 = notes[
            (notes['ID_etudiant'] == ID) &
            (notes['niveau'] == 2) &
            (notes['semestre'] == 1)
        ]
        
        if len(notes_s3) > 0:
            moyenne_s3 = notes_s3['note'].mean()
            note_projet = moyenne_s3 + np.random.uniform(-2, 2)
            note_projet = max(5, min(20, note_projet))
            note_projet = round(note_projet * 2) / 2
            
            projets.append({
                'ID_etudiant': ID,
                'annee_academique': annee_projet,
                'niveau': 2,
                'semestre': 4,
                'titre_projet': 'Résolution de problème en ingénierie',
                'type_projet': 'Tutoré',
                'note_projet': note_projet,
                'niveau_participation': profil_config['participation_projets'],
                'nb_membres_groupe': np.random.randint(3, 5)
            })
    
    # Projet niveau 3 (S6)
    if profil in ['excellent', 'bon', 'moyen', 'difficulte_assidu', 'reussite_absent']:
        annee_projet = f"{year_entree + 2}-{year_entree + 3}"
        
        notes_s5 = notes[
            (notes['ID_etudiant'] == ID) &
            (notes['niveau'] == 3) &
            (notes['semestre'] == 1)
        ]
        
        if len(notes_s5) > 0:
            moyenne_s5 = notes_s5['note'].mean()
            note_projet = moyenne_s5 + np.random.uniform(-1.5, 1.5)
            note_projet = max(7, min(20, note_projet))
            note_projet = round(note_projet * 2) / 2
            
            # Titre selon département
            if code_dept in titres_projets:
                titre = np.random.choice(titres_projets[code_dept])
            else:
                titre = 'Projet spécialisé'
            
            projets.append({
                'ID_etudiant': ID,
                'annee_academique': annee_projet,
                'niveau': 3,
                'semestre': 6,
                'titre_projet': titre,
                'type_projet': 'Tutoré',
                'note_projet': note_projet,
                'niveau_participation': profil_config['participation_projets'],
                'nb_membres_groupe': np.random.randint(2, 4)
            })

df_projets = pd.DataFrame(projets)
df_projets.to_csv('data/raw/projets_tutores.csv', index=False, encoding='utf-8')
print(f"   ✅ {len(df_projets)} projets tutorés générés")

# ============================================================================
# GÉNÉRATION DES STAGES
# ============================================================================
print("\n🏢 2. Génération des stages...")

def generer_note_stage(profil, niveau):
    """Génère une note de stage selon profil"""
    profil_config = params['profils_etudiants'][profil]
    note_min = profil_config['notes_min']
    note_max = profil_config['notes_max']
    
    # Stages sont généralement mieux notés
    bonus = 1.5
    note = np.random.uniform(note_min + bonus, note_max + bonus)
    note = max(8, min(20, note))
    return round(note * 2) / 2

def get_appreciation(note):
    """Retourne l'appréciation selon note"""
    if note >= 16:
        return "Très Bien"
    elif note >= 14:
        return "Bien"
    elif note >= 12:
        return "Assez Bien"
    elif note >= 10:
        return "Passable"
    else:
        return "Insuffisant"

stages = []

for _, etudiant in etudiants.iterrows():
    profil = etudiant['profil']
    ID = etudiant['ID_etudiant']
    year_entree = etudiant['annee_entree']
    
    # Stage ouvrier niveau 1
    annee_stage = f"{year_entree}-{year_entree + 1}"
    note_stage = generer_note_stage(profil, 1)
    
    stages.append({
        'ID_etudiant': ID,
        'annee_academique': annee_stage,
        'niveau': 1,
        'type_stage': 'Stage ouvrier',
        'duree_semaines': 4,
        'entreprise': np.random.choice(entreprises),
        'note_stage': note_stage,
        'appreciation': get_appreciation(note_stage)
    })
    
    # Stage ouvrier niveau 2
    if profil != 'echec':
        annee_stage = f"{year_entree + 1}-{year_entree + 2}"
        note_stage = generer_note_stage(profil, 2)
        
        stages.append({
            'ID_etudiant': ID,
            'annee_academique': annee_stage,
            'niveau': 2,
            'type_stage': 'Stage ouvrier',
            'duree_semaines': 4,
            'entreprise': np.random.choice(entreprises),
            'note_stage': note_stage,
            'appreciation': get_appreciation(note_stage)
        })
    
    # Stage agent de maîtrise niveau 3
    if profil in ['excellent', 'bon', 'moyen', 'difficulte_assidu', 'reussite_absent']:
        annee_stage = f"{year_entree + 2}-{year_entree + 3}"
        note_stage = generer_note_stage(profil, 3)
        
        stages.append({
            'ID_etudiant': ID,
            'annee_academique': annee_stage,
            'niveau': 3,
            'type_stage': 'Stage agent de maîtrise',
            'duree_semaines': 8,
            'entreprise': np.random.choice(entreprises),
            'note_stage': note_stage,
            'appreciation': get_appreciation(note_stage)
        })
    
    # Stage agent de maîtrise niveau 4
    if profil in ['excellent', 'bon', 'moyen', 'reussite_absent']:
        annee_stage = f"{year_entree + 3}-{year_entree + 4}"
        note_stage = generer_note_stage(profil, 4)
        
        stages.append({
            'ID_etudiant': ID,
            'annee_academique': annee_stage,
            'niveau': 4,
            'type_stage': 'Stage agent de maîtrise',
            'duree_semaines': 8,
            'entreprise': np.random.choice(entreprises),
            'note_stage': note_stage,
            'appreciation': get_appreciation(note_stage)
        })
    
    # Stage pré-ingénieur niveau 5
    if profil in ['excellent', 'bon', 'moyen']:
        annee_stage = f"{year_entree + 4}-{year_entree + 5}"
        note_stage = generer_note_stage(profil, 5)
        
        stages.append({
            'ID_etudiant': ID,
            'annee_academique': annee_stage,
            'niveau': 5,
            'type_stage': 'Stage pré-ingénieur',
            'duree_semaines': 12,
            'entreprise': np.random.choice(entreprises),
            'note_stage': note_stage,
            'appreciation': get_appreciation(note_stage)
        })

df_stages = pd.DataFrame(stages)
df_stages.to_csv('data/raw/stages.csv', index=False, encoding='utf-8')
print(f"   ✅ {len(df_stages)} stages générés")

# ============================================================================
# STATISTIQUES
# ============================================================================
print("\n📊 Statistiques:")

print(f"\n   Projets tutorés:")
print(f"   - Total: {len(df_projets)}")
print(f"   - Note moyenne: {df_projets['note_projet'].mean():.2f}/20")

print(f"\n   Stages:")
print(f"   - Total: {len(df_stages)}")
print(f"   - Note moyenne: {df_stages['note_stage'].mean():.2f}/20")
for type_stage in df_stages['type_stage'].unique():
    nb = len(df_stages[df_stages['type_stage'] == type_stage])
    print(f"   - {type_stage}: {nb}")

# ============================================================================
# RÉCAPITULATIF
# ============================================================================
print("\n" + "=" * 60)
print("✅ PROJETS ET STAGES GÉNÉRÉS AVEC SUCCÈS !")
print("=" * 60)
print(f"\n📁 Fichiers créés:")
print(f"   - projets_tutores.csv ({len(df_projets)} lignes)")
print(f"   - stages.csv ({len(df_stages)} lignes)")
print("\n🎯 Prochaine étape: Exécuter script 7 (infrastructures)")
print("=" * 60)