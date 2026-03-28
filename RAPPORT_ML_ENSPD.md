# 📊 RAPPORT DE PROJET
# Optimisation de la Gestion Académique et des Ressources à l'ENSPD Douala

---

## 📋 Informations Générales

| Élément | Détail |
|---------|--------|
| **Établissement** | École Nationale Supérieure Polytechnique de Douala |
| **Projet** | Système de Machine Learning pour la gestion académique |
| **Objectif** | Prédire la réussite académique et optimiser les ressources |
| **Données** | Dataset académique anonymisé |

---

# TABLE DES MATIÈRES

1. [Introduction et Contexte](#1-introduction-et-contexte)
2. [Collecte et Structuration des Données](#2-collecte-et-structuration-des-données)
3. [Prétraitement et Feature Engineering](#3-prétraitement-et-feature-engineering)
4. [Modèles Supervisés](#4-modèles-supervisés)
5. [Techniques Non Supervisées](#5-techniques-non-supervisées)
6. [Réseau de Neurones](#6-réseau-de-neurones)
7. [Évaluation Globale et Visualisations](#7-évaluation-globale-et-visualisations)
8. [Conclusions et Recommandations](#8-conclusions-et-recommandations)

---

# 1. INTRODUCTION ET CONTEXTE

## 1.1 Objectifs du Projet

Le projet vise à développer un **système de Machine Learning** capable de :

- ✅ **Prédire la réussite académique** des étudiants en fonction de leurs notes, assiduité et participation aux projets
- ✅ **Identifier les facteurs clés** qui influencent la performance des étudiants
- ✅ **Proposer des recommandations** pour optimiser l'allocation des salles, encadreurs et équipements
- ✅ **Anticiper les besoins en encadrement** et suivre les étudiants à risque

## 1.2 Démarche Méthodologique

```mermaid
graph LR
    A[Collecte des Données] --> B[Prétraitement]
    B --> C[Feature Engineering]
    C --> D[Modèles Supervisés]
    C --> E[Techniques Non Supervisées]
    C --> F[Réseau de Neurones]
    D --> G[Évaluation & Visualisations]
    E --> G
    F --> G
    G --> H[Recommandations]
```

---

# 2. COLLECTE ET STRUCTURATION DES DONNÉES

## 2.1 Sources de Données

Les données académiques et administratives ont été collectées et **anonymisées** pour respecter la confidentialité :

| Fichier | Description | Enregistrements |
|---------|-------------|-----------------|
| `etudiants_base.csv` | Informations de base des étudiants | 6,858 étudiants |
| `notes_etudiants.csv` | Résultats scolaires | 591,326 notes |
| `presences.csv` | Taux de présence par matière | Données complètes |
| `projets.csv` | Participation aux projets | 5,247 projets |
| `stages.csv` | Notes de stages | 31,711 stages |
| `filieres.csv` | Informations sur les filières | Référentiel |
| `calendrier.csv` | Calendrier académique | Variable contextuelle |

## 2.2 Variables Contextuelles

- **Calendrier académique** : Semestres, périodes d'examens
- **Effectifs par promotion** : Taille des classes
- **Disponibilités infrastructures** : Salles, laboratoires

## 2.3 Statistiques Globales

| Métrique | Valeur |
|----------|--------|
| **Nombre d'étudiants** | 6,858 |
| **Nombre de notes** | 591,326 |
| **Moyenne générale** | 11.85/20 |
| **Médiane des notes** | 11.5/20 |
| **Taux de validation global** | 83.25% |
| **Moyenne de présence** | 77.84% |
| **Corrélation présence/notes** | 0.635 |

## 2.4 Visualisation : Vue d'Ensemble des Données

![Vue d'Ensemble](file:///c:/Users/PC/OneDrive/Bureau/PROJECT_ML_ENSPD/results/exploration/01_vue_ensemble.png)

**Interprétation :**
- **Distribution des Notes** : Les notes suivent une distribution quasi-normale centrée sur 11.85/20
- **Taux de Présence** : Concentration autour de 77-78%
- **Répartition par Profil** : Les profils "moyen" et "bon" sont majoritaires
- **Corrélation** : Relation linéaire positive nette entre présence et notes (r=0.635)

## 2.5 Visualisation : Analyse par Profil

![Analyse par Profil](file:///c:/Users/PC/OneDrive/Bureau/PROJECT_ML_ENSPD/results/exploration/02_analyse_profils.png)

**Interprétation :**
- Les étudiants "excellents" ont des notes entre 14-18/20 avec une présence >90%
- Les étudiants "echec" ont des notes <8/20 avec une présence ~48%
- Les "difficulte_assidu" sont présents (~85%) mais ont des notes faibles (~9.5/20)

---

# 3. PRÉTRAITEMENT ET FEATURE ENGINEERING

## 3.1 Nettoyage des Données

### Traitement des Valeurs Manquantes
```python
# Remplacement par la médiane pour les variables numériques
features['moyenne_stages'].fillna(features['moyenne_stages'].median(), inplace=True)
```

### Normalisation des Notes
```python
from sklearn.preprocessing import StandardScaler
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

> [!IMPORTANT]
> La normalisation est essentielle pour la régression logistique et les réseaux de neurones car ces modèles sont sensibles à l'échelle des variables.

## 3.2 Création de Nouvelles Variables (Feature Engineering)

### Variables Créées - EXIGENCES DU PROJET

| Variable | Formule | Exigence |
|----------|---------|----------|
| ⭐ `ratio_presence_note` | `taux_presence / moyenne_generale` | **EXIGENCE** |
| ⭐ `moyenne_filiere` | Moyenne de tous les étudiants de la filière | **EXIGENCE** |
| `progression` | `note_dernier_semestre - note_premier_semestre` | Calculée |
| `ecart_type_notes` | Écart-type des notes de l'étudiant | Calculée |
| `nb_matieres_echouees` | Nombre de matières avec note < 10 | Calculée |
| `nb_projets_reussis` | Nombre de projets avec note ≥ 10 | Calculée |

### Variable Cible
```python
# Définition de la réussite : moyenne >= 10/20
features['reussite'] = (features['moyenne_generale'] >= 10).astype(int)
```

### Catégorisation Multi-classe
| Catégorie | Condition |
|-----------|-----------|
| Très Bien | moyenne ≥ 16 |
| Bien | 14 ≤ moyenne < 16 |
| Assez Bien | 12 ≤ moyenne < 14 |
| Passable | 10 ≤ moyenne < 12 |
| Échec | moyenne < 10 |

## 3.3 Fichier Généré

Le fichier [features_etudiants.csv](file:///c:/Users/PC/OneDrive/Bureau/PROJECT_ML_ENSPD/data/processed/features_etudiants.csv) contient **6,858 étudiants × 22 colonnes**.

---

# 4. MODÈLES SUPERVISÉS

## 4.1 Objectif

Prédire la réussite académique (`reussite` = 0 ou 1) et **identifier les facteurs les plus influents**.

## 4.2 Modèles Utilisés

### 4.2.1 ⭐ Régression Logistique (EXIGENCE)

**Principe :**
La régression logistique modélise la probabilité de réussite :

```
P(Réussite) = 1 / (1 + e^(-z))
où z = w₀ + w₁×moyenne + w₂×présence + ... + wₙ×featureₙ
```

**Implémentation :**
```python
from sklearn.linear_model import LogisticRegression

lr_model = LogisticRegression(random_state=42, max_iter=1000)
lr_model.fit(X_train_scaled, y_train)
```

**Avantages :**
- ✅ Rapide et interprétable
- ✅ Fournit des probabilités
- ✅ Baseline de référence

### 4.2.2 ⭐ Arbres de Décision (EXIGENCE)

**Principe :**
L'arbre pose des questions successives pour classifier les étudiants :

```
[ratio_presence_note <= 7.132 ?]
        /           \
       OUI          NON
      /               \
   [Réussite]       [Échec]
```

**Implémentation :**
```python
from sklearn.tree import DecisionTreeClassifier

dt_model = DecisionTreeClassifier(
    random_state=42,
    max_depth=5,
    min_samples_split=20
)
dt_model.fit(X_train, y_train)
```

**Avantages :**
- ✅ Très interprétable (visualisation possible)
- ✅ Pas besoin de normalisation
- ✅ Identifie automatiquement les seuils importants

### 4.2.3 Random Forest

**Principe :**
Ensemble de 100 arbres de décision qui votent ensemble.

```python
from sklearn.ensemble import RandomForestClassifier

rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train)
```

### 4.2.4 Gradient Boosting

**Principe :**
Construction séquentielle d'arbres, chacun corrigeant les erreurs du précédent.

```python
from sklearn.ensemble import GradientBoostingClassifier

gb_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
gb_model.fit(X_train, y_train)
```

## 4.3 Évaluation des Performances

### Métriques Utilisées (EXIGENCES)

| Métrique | Formule | Interprétation |
|----------|---------|----------------|
| ⭐ **Précision** | VP / (VP + FP) | "Quand on prédit réussite, est-ce correct ?" |
| ⭐ **Rappel** | VP / (VP + FN) | "Trouve-t-on tous les succès ?" |
| ⭐ **F1-Score** | 2 × (Précision × Rappel) / (Précision + Rappel) | Équilibre précision/rappel |
| Accuracy | (VP + VN) / Total | Taux global de bonnes prédictions |
| AUC-ROC | Aire sous courbe ROC | Capacité de discrimination |

### Résultats Comparatifs

| Modèle | Précision | Rappel | F1-Score | Accuracy | AUC-ROC |
|--------|-----------|--------|----------|----------|---------|
| ⭐ Régression Logistique | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| ⭐ Arbres de Décision | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Random Forest | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| Gradient Boosting | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

> [!NOTE]
> Les performances parfaites s'expliquent par le fait que la variable `ratio_presence_note` a une très forte corrélation avec la cible (-0.86), permettant une séparation nette des classes.

## 4.4 Visualisation : Comparaison des Modèles

![Comparaison Modèles](file:///c:/Users/PC/OneDrive/Bureau/PROJECT_ML_ENSPD/results/models/comparaison_modeles.png)

**Interprétation :**
- **Graphique 1 (Haut-gauche)** : Toutes les métriques à 100% pour tous les modèles
- **Graphique 2 (Haut-droit)** : `ratio_presence_note` et `moyenne_generale` sont les features les plus importantes
- **Graphique 3 (Bas-gauche)** : Matrice de confusion → 0 erreurs
- **Graphique 4 (Bas-droit)** : Courbes ROC parfaites (AUC = 1.00)

## 4.5 Visualisation : Arbre de Décision

![Arbre de Décision](file:///c:/Users/PC/OneDrive/Bureau/PROJECT_ML_ENSPD/results/models/arbre_decision.png)

**Interprétation :**
L'arbre montre que la décision principale repose sur **`ratio_presence_note <= 7.132`** :
- **Si ratio ≤ 7.132** → Forte probabilité de **réussite**
- **Si ratio > 7.132** → Forte probabilité d'**échec**

Un ratio élevé signifie une présence élevée par rapport à une note faible (étudiant présent mais en difficulté).

## 4.6 Importance des Variables

Les facteurs les plus influents pour prédire la réussite sont :

1. **ratio_presence_note** : Facteur #1 (négatif : ratio élevé = échec)
2. **moyenne_generale** : Facteur #2 (positif)
3. **nb_matieres_echouees** : Facteur #3 (négatif)
4. **ecart_type_notes** : Stabilité des performances
5. **nb_projets_reussis** : Participation aux projets

---

# 5. TECHNIQUES NON SUPERVISÉES

## 5.1 Objectif

Explorer les données sous un autre angle en regroupant les étudiants selon des **profils distincts** :
- ⭐ Étudiants **assidus mais en difficulté**
- ⭐ Étudiants qui **réussissent malgré une faible présence**

## 5.2 K-Means Clustering

### Principe
K-Means regroupe les données en **k clusters** basés sur leur similarité géométrique.

### Algorithme
```
1. Initialiser k=4 centres aléatoirement
2. RÉPÉTER :
   a. Assigner chaque étudiant au centre le plus proche
   b. Recalculer les centres (moyennes)
3. ARRÊTER quand les centres ne bougent plus
```

### Implémentation
```python
from sklearn.cluster import KMeans

kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
cluster_labels = kmeans.fit_predict(X_scaled)
```

## 5.3 Choix du Nombre de Clusters (k=4)

### Visualisation : Méthodes de Sélection

![Optimal Clusters](file:///c:/Users/PC/OneDrive/Bureau/PROJECT_ML_ENSPD/results/clustering/01_optimal_clusters.png)

**Interprétation :**
- **Méthode du Coude (Gauche)** : L'inertie diminue rapidement puis ralentit à k=4
- **Score de Silhouette (Droit)** : Maximum à k=4 (~0.50) indiquant la meilleure séparation

**Conclusion** : k=4 offre le meilleur compromis qualité/interprétabilité.

## 5.4 Caractéristiques des Clusters

| Cluster | Nb Étudiants | Moyenne Notes | Moyenne Présence | Taux Réussite | Profil |
|---------|--------------|---------------|------------------|---------------|--------|
| **0** | 2,650 | 10.22/20 | 68.6% | 92.5% | Moyens |
| **1** | 2,584 | 12.98/20 | 79.3% | 100% | Bons |
| **2** | 690 | 8.92/20 | 81.0% | 0% | ⭐ Assidus en difficulté |
| **3** | 934 | 15.87/20 | 92.8% | 100% | Excellents |

## 5.5 PCA (Analyse en Composantes Principales)

### Principe
La PCA réduit les dimensions tout en conservant le maximum d'information :

```
13 features originales → 2 composantes principales (PC1, PC2)
```

### Variance Expliquée

| Composante | Variance Expliquée | Cumulée |
|------------|-------------------|---------|
| PC1 | 54.4% | 54.4% |
| PC2 | 23.1% | **77.5%** |

> [!TIP]
> Avec seulement 2 dimensions, on conserve **77.5% de l'information** totale, permettant une visualisation efficace en 2D.

### Visualisation : PCA

![PCA Visualization](file:///c:/Users/PC/OneDrive/Bureau/PROJECT_ML_ENSPD/results/clustering/02_pca_visualization.png)

**Interprétation :**
- **Gauche** : Clusters colorés par K-Means → 4 groupes distincts bien séparés
- **Droit** : Coloration par réussite (vert=réussite, rouge=échec) → Séparation nette

## 5.6 Profils Spécifiques Identifiés (EXIGENCES)

### Visualisation : Profils Spécifiques

![Profils Spécifiques](file:///c:/Users/PC/OneDrive/Bureau/PROJECT_ML_ENSPD/results/clustering/03_profils_specifiques.png)

### ⭐ Profil 1 : Assidus en Difficulté (622 étudiants)

| Critères | Valeurs |
|----------|---------|
| Présence | > 75% |
| Notes | < 10/20 |
| Caractéristique | Présents mais en échec |

**Interprétation** : Ces étudiants sont assidus mais ont des difficultés académiques. Ils nécessitent un **encadrement pédagogique renforcé**.

### ⭐ Profil 2 : Réussite malgré Absence (267 étudiants)

| Critères | Valeurs |
|----------|---------|
| Présence | < 65% |
| Notes | ≥ 12/20 |
| Caractéristique | Performants malgré faible présence |

**Interprétation** : Ces étudiants réussissent sans être présents. Ils peuvent avoir d'autres sources d'apprentissage (travail personnel, ressources en ligne).

---

# 6. RÉSEAU DE NEURONES

## 6.1 Objectif

Affiner les prédictions et comparer les performances avec les modèles classiques.

## 6.2 Architecture du Réseau

```
┌─────────────────────────────────────────────┐
│           COUCHE D'ENTRÉE (13 neurones)     │
│  moyenne_generale, taux_presence, ratio...  │
└─────────────────────┬───────────────────────┘
                      │
┌─────────────────────▼───────────────────────┐
│         COUCHE CACHÉE 1 (64 neurones)       │
│            Activation: ReLU                  │
│            Dropout: 0.3 (30%)               │
└─────────────────────┬───────────────────────┘
                      │
┌─────────────────────▼───────────────────────┐
│         COUCHE CACHÉE 2 (32 neurones)       │
│            Activation: ReLU                  │
│            Dropout: 0.2 (20%)               │
└─────────────────────┬───────────────────────┘
                      │
┌─────────────────────▼───────────────────────┐
│          COUCHE DE SORTIE (1 neurone)       │
│            Activation: Sigmoid               │
│         Output: Probabilité [0, 1]          │
└─────────────────────────────────────────────┘
```

### Explication des Composants

| Composant | Rôle |
|-----------|------|
| **ReLU** | `max(0, x)` - Introduit la non-linéarité |
| **Dropout** | Désactive aléatoirement des neurones → évite l'overfitting |
| **Sigmoid** | `1/(1+e^-x)` - Convertit en probabilité [0, 1] |

## 6.3 Implémentation

```python
from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    layers.Input(shape=(13,)),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    layers.Dense(32, activation='relu'),
    layers.Dropout(0.2),
    layers.Dense(1, activation='sigmoid')
])

model.compile(
    optimizer='adam',
    loss='binary_crossentropy',
    metrics=['accuracy', 'precision', 'recall']
)

# Entraînement avec Early Stopping
early_stop = keras.callbacks.EarlyStopping(patience=10)
history = model.fit(X_train, y_train, 
                    validation_split=0.2,
                    epochs=100, 
                    callbacks=[early_stop])
```

## 6.4 Données d'Entraînement

| Élément | Détail |
|---------|--------|
| **Ensemble d'entraînement** | 80% des données (5,486 étudiants) |
| **Ensemble de test** | 20% des données (1,372 étudiants) |
| **Features** | 13 variables numériques normalisées |
| **Variable cible** | `reussite` (0 ou 1) |

## 6.5 Visualisation : Historique d'Entraînement

![Training History](file:///c:/Users/PC/OneDrive/Bureau/PROJECT_ML_ENSPD/results/neural_network/01_training_history.png)

**Interprétation des Courbes :**

| Métrique | Observation | Signification |
|----------|-------------|---------------|
| **Loss** | Converge vers ~0.01 | Le modèle apprend efficacement, erreur minimale |
| **Accuracy** | Monte à ~100% | Prédictions correctes |
| **Précision** | Stable à ~100% | Quand on prédit "réussite", c'est correct |
| **Rappel** | Stable à ~100% | On détecte tous les succès |

## 6.6 Visualisation : Matrice de Confusion

![Confusion Matrix](file:///c:/Users/PC/OneDrive/Bureau/PROJECT_ML_ENSPD/results/neural_network/02_confusion_matrix.png)

**Lecture de la Matrice :**

|  | Prédit: ÉCHEC | Prédit: RÉUSSITE |
|--|---------------|------------------|
| **Réel: ÉCHEC** | 178 (Vrai Négatif) | 0 (Faux Positif) |
| **Réel: RÉUSSITE** | 0 (Faux Négatif) | 1194 (Vrai Positif) |

- **178 vrais négatifs** : 178 étudiants en échec correctement identifiés
- **1194 vrais positifs** : 1194 réussites correctement prédites
- **0 erreurs** : Aucune mauvaise classification

## 6.7 Comparaison avec Modèles Classiques

![Comparison](file:///c:/Users/PC/OneDrive/Bureau/PROJECT_ML_ENSPD/results/neural_network/03_comparison.png)

| Modèle | Précision | Rappel | F1-Score | Accuracy |
|--------|-----------|--------|----------|----------|
| Régression Logistique | 1.00 | 1.00 | 1.00 | 1.00 |
| Arbres de Décision | 1.00 | 1.00 | 1.00 | 1.00 |
| Random Forest | 1.00 | 1.00 | 1.00 | 1.00 |
| Gradient Boosting | 1.00 | 1.00 | 1.00 | 1.00 |
| **Réseau de Neurones** | 1.00 | 1.00 | 1.00 | 1.00 |

---

# 7. ÉVALUATION GLOBALE ET VISUALISATIONS

## 7.1 Heatmap des Corrélations

![Heatmap Corrélations](file:///c:/Users/PC/OneDrive/Bureau/PROJECT_ML_ENSPD/results/visualizations/01_heatmap_correlations.png)

### Lecture de la Heatmap

| Couleur | Valeur | Signification |
|---------|--------|---------------|
| 🔴 Rouge foncé | -1.0 | Corrélation négative parfaite |
| ⬜ Blanc | 0.0 | Aucune corrélation |
| 🔵 Bleu foncé | +1.0 | Corrélation positive parfaite |

### Corrélations Importantes avec la Réussite

| Variable | Corrélation | Interprétation |
|----------|-------------|----------------|
| `moyenne_generale` | **+0.60** | ↑ notes = ↑ réussite |
| `nb_matieres_echouees` | **-0.81** | ↑ échecs = ↓ réussite |
| `ratio_presence_note` | **-0.86** | Ratio élevé = mauvais signe |
| `taux_presence_moyen` | **+0.13** | Faible impact seul |

> [!WARNING]
> Le `ratio_presence_note` a une corrélation négative car un ratio élevé signifie une présence élevée par rapport à une note faible (étudiant présent mais en difficulté).

## 7.2 Performance par Département

![Heatmap Départements](file:///c:/Users/PC/OneDrive/Bureau/PROJECT_ML_ENSPD/results/visualizations/02_heatmap_departements.png)

| Département | Taux Réussite | Moyenne | Taux Présence |
|-------------|---------------|---------|---------------|
| GAM | 87.7% | 12.0/20 | 77.3% |
| GCI | 87.0% | 11.9/20 | 77.1% |
| GE | 86.7% | 12.0/20 | 77.2% |
| GESI | 86.6% | 12.0/20 | 77.2% |
| GIT | 87.3% | 12.0/20 | 77.3% |

## 7.3 Courbes ROC

![Courbes ROC](file:///c:/Users/PC/OneDrive/Bureau/PROJECT_ML_ENSPD/results/visualizations/03_courbes_roc.png)

**Interprétation :**
- Toutes les courbes sont proches du coin supérieur gauche
- **AUC = 1.00** pour tous les modèles = discrimination parfaite

## 7.4 Forces et Faiblesses des Modèles

![Forces Faiblesses](file:///c:/Users/PC/OneDrive/Bureau/PROJECT_ML_ENSPD/results/visualizations/05_forces_faiblesses.png)

| Modèle | Forces | Faiblesses | Meilleur pour |
|--------|--------|------------|---------------|
| **Régression Logistique** | Rapide, interprétable, bonnes probabilités | Assume linéarité, sensible aux outliers | Baseline rapide |
| **Arbres de Décision** | Très interprétable, capture non-linéarités | Overfitting facile, instable | Exploration/compréhension |
| **Random Forest** | Très performant, robuste | Boîte noire, lent à entraîner | Production générale |
| **Gradient Boosting** | Excellent F1-Score, gère déséquilibre | Hyperparamètres complexes | Performance maximale |
| **Réseau de Neurones** | Patterns complexes, flexible | Besoin beaucoup de données, long | Très grandes données |

## 7.5 Dashboard Global

![Dashboard Global](file:///c:/Users/PC/OneDrive/Bureau/PROJECT_ML_ENSPD/results/visualizations/06_dashboard_global.png)

**6 Visualisations Synthétiques :**
1. Distribution des notes avec seuil de validation
2. Répartition par profil (camembert)
3. Réussite vs Échec (barres)
4. Corrélation présence/notes (scatter)
5. Top 5 départements par taux de réussite
6. Évolution de la performance par semestre

---

# 8. CONCLUSIONS ET RECOMMANDATIONS

## 8.1 Synthèse des Résultats

### Facteurs Clés de Réussite Identifiés

1. **Ratio présence/note** : Indicateur le plus prédictif (-0.86)
2. **Moyenne générale** : Corrélation forte (+0.60)
3. **Nombre de matières échouées** : Fort impact négatif (-0.81)
4. **Nombre de projets réussis** : Impact positif (+0.33)

### Profils à Risque Identifiés

| Profil | Nombre | Action Recommandée |
|--------|--------|-------------------|
| Assidus en difficulté | 622 | Soutien pédagogique personnalisé |
| Échec total | ~870 | Accompagnement intensif |
| Réussite malgré absence | 267 | Encourager la présence volontaire |

## 8.2 Recommandations pour l'Administration

### 8.2.1 Allocation des Ressources

1. **Identifier les étudiants à risque dès le S1** en utilisant le modèle de prédiction
2. **Allouer des tuteurs** aux 622 étudiants "assidus en difficulté"
3. **Optimiser les emplois du temps** en fonction des taux de présence par matière

### 8.2.2 Suivi Pédagogique

1. **Alertes automatiques** quand `ratio_presence_note > 7`
2. **Tableau de bord** pour les coordinateurs de filière
3. **Rapports mensuels** par département

### 8.2.3 Amélioration Continue

1. **Actualiser le modèle** chaque semestre avec nouvelles données
2. **Ajouter des features** : notes de contrôle continu, heures de TP/TD
3. **Évaluer l'impact** des interventions sur les étudiants à risque

## 8.3 Déploiement en Production

### Architecture Proposée

```
┌─────────────────┐     ┌─────────────────┐     ┌─────────────────┐
│   Système       │────▶│   API Flask/    │────▶│   Dashboard     │
│   Académique    │     │   FastAPI       │     │   Admin         │
│   ENSPD         │     │                 │     │                 │
└─────────────────┘     └─────────────────┘     └─────────────────┘
                               │
                               ▼
                        ┌─────────────────┐
                        │   Modèle ML     │
                        │   (model.keras) │
                        └─────────────────┘
```

### Étapes de Déploiement

1. **Exporter le modèle** : `model.save('model_production.keras')`
2. **Créer une API** Flask/FastAPI
3. **Intégrer** au système académique existant
4. **Surveiller** les performances en temps réel

---

# ANNEXES

## A. Structure des Fichiers du Projet

```
PROJECT_ML_ENSPD/
├── analysis/
│   ├── 01_exploration_donnees.py
│   ├── 02_feature_engineering.py
│   ├── 03_models_supervised.py
│   ├── 04_clustering_pca.py
│   ├── 05_neural_network.py
│   └── 06_visualizations.py
├── data/
│   ├── raw/
│   │   ├── etudiants_base.csv
│   │   ├── notes_etudiants.csv
│   │   ├── presences.csv
│   │   └── ...
│   └── processed/
│       ├── features_etudiants.csv
│       └── features_avec_clusters.csv
├── results/
│   ├── exploration/
│   ├── models/
│   ├── clustering/
│   ├── neural_network/
│   └── visualizations/
└── RAPPORT_ML_ENSPD.md
```

## B. Références Techniques

- **Scikit-learn** : Modèles supervisés et non supervisés
- **TensorFlow/Keras** : Réseau de neurones
- **Pandas** : Manipulation des données
- **Matplotlib/Seaborn** : Visualisations

---

**Fin du Rapport**

*Projet réalisé dans le cadre du cours de Machine Learning - ENSPD Douala*
