# Cellule 1 : Imports
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import warnings
warnings.filterwarnings('ignore')

from statsmodels.tsa.stattools import adfuller, kpss
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.stats.diagnostic import acorr_ljungbox

# Cellule 2 : Chargement
df = pd.read_excel(r'C:\Users\PC\OneDrive\Bureau\PROJECT_ML_ENSPD\New folder\1-Ventes_Mobiles.xlsx')
df.columns = ['Date', 'Valeur']
df['Date'] = pd.to_datetime(df['Date'], dayfirst=True)
df = df.sort_values('Date').reset_index(drop=True)

ts = df.set_index('Date')['Valeur']
ts.index = pd.DatetimeIndex(ts.index, freq='D')

print("Premières lignes :")
print(df.head())
print("\nDernières lignes :")
print(df.tail())
print("\nStatistiques descriptives :")
print(df['Valeur'].describe())

# Cellule 3 : Graphique
plt.figure(figsize=(14, 5))
plt.plot(ts.index, ts.values, color='steelblue', linewidth=0.8)
plt.title("Ventes de Téléphones Mobiles – 2021 à 2023", fontsize=14)
plt.xlabel("Date")
plt.ylabel("Ventes")
plt.tight_layout()
plt.show()

#On observe une tendance haussière forte et linéaire (≈ 100 → 660). Des oscillations régulières hebdomadaires (période = 7 jours) sont visibles. 
# L'amplitude des fluctuations reste stable → modèle ADDITIF.


# Décomposition additive, période = 7
decomp = seasonal_decompose(ts, model='additive', period=7)

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
axes[0].plot(ts, color='steelblue'); axes[0].set_title('Série originale Y(t)')
axes[1].plot(decomp.trend, color='red'); axes[1].set_title('Tendance T(t)')
axes[2].plot(decomp.seasonal, color='green'); axes[2].set_title('Saisonnalité S(t)')
axes[3].plot(decomp.resid, color='orange'); axes[3].set_title('Résidus ε(t)')
axes[3].axhline(0, linestyle='--', color='black')
plt.tight_layout()
plt.show()

# ACF des résidus de décomposition
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
plot_acf(decomp.resid.dropna(), lags=40, ax=axes[0])
axes[0].set_title("ACF des résidus")
plot_pacf(decomp.resid.dropna(), lags=40, ax=axes[1])
axes[1].set_title("PACF des résidus")
plt.tight_layout()
plt.show()

#Les résidus semblent aléatoires autour de 0. L'ACF ne montre pas d'autocorrélation significative persistante 
# → la décomposition est satisfaisante.

# TEST ADF – Série originale
print("=== TEST ADF – Série originale ===")
adf = adfuller(ts, autolag='AIC')
print(f"Statistique ADF : {adf[0]:.4f}")
print(f"p-value         : {adf[1]:.6f}")
print(f"Valeurs critiques: {adf[4]}")
# → p-value > 0.05 = NON STATIONNAIRE

# TEST KPSS – Série originale
print("=== TEST KPSS – Série originale ===")
kpss_r = kpss(ts, regression='ct', nlags='auto')
print(f"Statistique KPSS : {kpss_r[0]:.4f}")
print(f"p-value          : {kpss_r[1]:.6f}")
# → p-value < 0.05 = NON STATIONNAIRE (confirme ADF)

# Différenciation d=1 (éliminer la tendance)
ts_diff1 = ts.diff().dropna()

fig, axes = plt.subplots(2, 1, figsize=(14, 8))
axes[0].plot(ts, color='steelblue'); axes[0].set_title('Série originale – Non stationnaire')
axes[1].plot(ts_diff1, color='green'); axes[1].set_title('Série différenciée d=1')
axes[1].axhline(0, linestyle='--', color='black')
plt.tight_layout()
plt.show()

# Re-tester ADF après diff
adf2 = adfuller(ts_diff1, autolag='AIC')
print(f"ADF après d=1 : p-value = {adf2[1]:.6f}")  # → doit être < 0.05

# Différenciation saisonnière D=1
ts_diff1_D1 = ts_diff1.diff(7).dropna()
adf3 = adfuller(ts_diff1_D1, autolag='AIC')
print(f"ADF après d=1, D=1 : p-value = {adf3[1]:.6f}")

#La série originale est non stationnaire (ADF p>0.05, KPSS p<0.05). 
# Après une différenciation ordinaire (d=1) et une différenciation saisonnière (D=1, s=7), la série devient stationnaire. → d = 1, D = 1, s = 7


# Série stationnaire finale
ts_stat = ts.diff().diff(7).dropna()

# Graphique ACF / PACF
fig, axes = plt.subplots(2, 2, figsize=(16, 10))

plot_acf(ts_stat, lags=40, ax=axes[0,0])
axes[0,0].set_title("ACF – Série stationnaire (40 lags)")

plot_pacf(ts_stat, lags=40, ax=axes[0,1])
axes[0,1].set_title("PACF – Série stationnaire (40 lags)")

plot_acf(ts_stat, lags=20, ax=axes[1,0])
axes[1,0].set_title("ACF – Zoom 20 lags")

plot_pacf(ts_stat, lags=20, ax=axes[1,1])
axes[1,1].set_title("PACF – Zoom 20 lags")

plt.tight_layout()
plt.show()

#Lecture de l'ACF :
#Lag 1 : pic significatif → q = 1
#Lag 7 : pic significatif → Q = 1

#Lecture du PACF :
#Lag 1 : pic significatif → p = 1
#Lag 7 : pic significatif → P = 1

#Modèles candidats proposés :
#SARIMA(1,1,1)(1,1,1)[7] ← modèle de référence
#SARIMA(0,1,1)(0,1,1)[7] ← modèle parcimonieux
#SARIMA(1,1,0)(1,1,0)[7] ← modèle AR pur

# Modèle 1
print("--- Modèle 1 : SARIMA(1,1,1)(1,1,1)[7] ---")
m1 = SARIMAX(ts, order=(1,1,1), seasonal_order=(1,1,1,7),
             enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
print(m1.summary())

# Modèle 2
print("--- Modèle 2 : SARIMA(0,1,1)(0,1,1)[7] ---")
m2 = SARIMAX(ts, order=(0,1,1), seasonal_order=(0,1,1,7),
             enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
print(m2.summary())

# Modèle 3
print("--- Modèle 3 : SARIMA(1,1,0)(1,1,0)[7] ---")
m3 = SARIMAX(ts, order=(1,1,0), seasonal_order=(1,1,0,7),
             enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)
print(m3.summary())

# Tableau comparatif AIC / BIC
comparison = pd.DataFrame({
    'Modèle'   : ['SARIMA(1,1,1)(1,1,1)[7]', 'SARIMA(0,1,1)(0,1,1)[7]', 'SARIMA(1,1,0)(1,1,0)[7]'],
    'AIC'      : [round(m1.aic,2), round(m2.aic,2), round(m3.aic,2)],
    'BIC'      : [round(m1.bic,2), round(m2.bic,2), round(m3.bic,2)],
    'Log-Vrais': [round(m1.llf,2), round(m2.llf,2), round(m3.llf,2)]
})
print(comparison.to_string(index=False))
print("\n→ Meilleur modèle = celui avec le plus petit AIC")

#Le modèle SARIMA(0,1,1)(0,1,1)[7] présente l'AIC le plus faible (9215.96) et le BIC le plus faible (9230.91) parmi les 3 modèles testés.
#  Il est aussi le plus parcimonieux avec seulement 2 paramètres. → Modèle retenu.


# Utiliser le meilleur modèle (remplacer best par m1, m2 ou m3)
best = m2  # ← ADAPTER selon résultat tableau AIC
residuals = best.resid

# Graphique des résidus
plt.figure(figsize=(14, 4))
plt.plot(residuals, color='orange', linewidth=0.7)
plt.axhline(0, color='black', linestyle='--')
plt.title("Résidus du modèle retenu")
plt.show()

# ACF et PACF des résidus
fig, axes = plt.subplots(1, 2, figsize=(14, 4))
plot_acf(residuals, lags=40, ax=axes[0])
axes[0].set_title("ACF des Résidus")
plot_pacf(residuals, lags=40, ax=axes[1])
axes[1].set_title("PACF des Résidus")
plt.tight_layout()
plt.show()

# Test de Ljung-Box
lb = acorr_ljungbox(residuals, lags=[7, 14, 21, 28], return_df=True)
print(lb)
# → Si toutes les p-values > 0.05 : résidus = bruit blanc ✅

#Règle de décision Ljung-Box :
#p-value > 0.05 → On ne rejette pas H0 → Résidus = bruit blanc → Modèle VALIDE ✅
#p-value < 0.05 → Structure résiduelle → modèle à revoir

# 12 prévisions futures
forecast = best.get_forecast(steps=12)
pred = forecast.predicted_mean
ci = forecast.conf_int(alpha=0.05)

# Tableau des prévisions
fc_df = pd.DataFrame({
    'Date'         : pred.index.strftime('%d/%m/%Y'),
    'Horizon h'    : range(1, 13),
    'Prévision'    : pred.values.round(2),
    'IC Inf 95%'   : ci.iloc[:,0].values.round(2),
    'IC Sup 95%'   : ci.iloc[:,1].values.round(2)
})
print(fc_df.to_string(index=False))

# Graphique final : historique + prévisions
fig, ax = plt.subplots(figsize=(14, 6))

# 90 derniers jours historiques
ts[-90:].plot(ax=ax, label='Historique', color='steelblue', linewidth=1.5)

# Prévisions
pred.plot(ax=ax, label='Prévisions SARIMA', color='crimson',
          linewidth=2, marker='o', markersize=5)

# Intervalle de confiance 95%
ax.fill_between(ci.index, ci.iloc[:,0], ci.iloc[:,1],
                alpha=0.3, color='crimson', label='IC 95%')

# Ligne de séparation
ax.axvline(x=ts.index[-1], color='black', linestyle='--', label='Fin historique')

ax.set_title("Série historique + 12 Prévisions SARIMA", fontsize=13)
ax.set_xlabel("Date"); ax.set_ylabel("Ventes")
ax.legend()
plt.tight_layout()
plt.show()

#Le modèle SARIMA retenu prédit une continuation de la tendance haussière sur les 12 jours. Les intervalles de confiance à 95% restent relativement étroits, 
# confirmant la fiabilité du modèle. Comparé au lissage de Holt (Excel), 
# le SARIMA modélise explicitement la saisonnalité et fournit des intervalles de confiance → il est plus fiable pour des prévisions à court terme.