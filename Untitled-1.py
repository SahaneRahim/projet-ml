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

# ── Chargement ─────────────────────────────────────────────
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

# ── Q2.1 Graphique série complète ──────────────────────────
plt.figure(figsize=(14, 5))
plt.plot(ts.index, ts.values, color='steelblue', linewidth=0.8)
plt.title("Ventes de Téléphones Mobiles – 2021 à 2023", fontsize=14)
plt.xlabel("Date")
plt.ylabel("Ventes")
plt.tight_layout()
plt.show()

# ── Q2.2 Décomposition ─────────────────────────────────────
decomp = seasonal_decompose(ts, model='additive', period=7)

fig, axes = plt.subplots(4, 1, figsize=(14, 10), sharex=True)
axes[0].plot(ts, color='steelblue')
axes[0].set_title('Série originale Y(t)')
axes[1].plot(decomp.trend, color='red')
axes[1].set_title('Tendance T(t)')
axes[2].plot(decomp.seasonal, color='green')
axes[2].set_title('Saisonnalité S(t)')
axes[3].plot(decomp.resid, color='orange')
axes[3].set_title('Résidus ε(t)')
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

# ── Q2.3 Tests de stationnarité ────────────────────────────
print("\n=== TEST ADF – Série originale ===")
adf = adfuller(ts, autolag='AIC')
print(f"Statistique ADF : {adf[0]:.4f}")
print(f"p-value         : {adf[1]:.6f}")
print(f"Valeurs critiques: {adf[4]}")

print("\n=== TEST KPSS – Série originale ===")
kpss_r = kpss(ts, regression='ct', nlags='auto')
print(f"Statistique KPSS : {kpss_r[0]:.4f}")
print(f"p-value          : {kpss_r[1]:.6f}")

# Différenciation d=1
ts_diff1 = ts.diff().dropna()
adf2 = adfuller(ts_diff1, autolag='AIC')
print(f"\nADF après d=1 : p-value = {adf2[1]:.6f}")

# Différenciation saisonnière D=1
ts_diff1_D1 = ts_diff1.diff(7).dropna()
adf3 = adfuller(ts_diff1_D1, autolag='AIC')
print(f"ADF après d=1 + D=1 : p-value = {adf3[1]:.6f}")

fig, axes = plt.subplots(3, 1, figsize=(14, 10))
axes[0].plot(ts, color='steelblue')
axes[0].set_title('Série originale – Non stationnaire')
axes[1].plot(ts_diff1, color='green')
axes[1].set_title('Après différenciation d=1')
axes[1].axhline(0, linestyle='--', color='black')
axes[2].plot(ts_diff1_D1, color='purple')
axes[2].set_title('Après différenciation d=1 + D=1 (saisonnière)')
axes[2].axhline(0, linestyle='--', color='black')
plt.tight_layout()
plt.show()

# ── Q2.4 ACF / PACF ────────────────────────────────────────
ts_stat = ts.diff().diff(7).dropna()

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

# ── Q2.5 Estimation des modèles ────────────────────────────
print("\nEstimation Modèle 1 : SARIMA(1,1,1)(1,1,1)[7] ...")
m1 = SARIMAX(ts, order=(1,1,1), seasonal_order=(1,1,1,7),
             enforce_stationarity=False,
             enforce_invertibility=False).fit(disp=False)
print(m1.summary())

print("\nEstimation Modèle 2 : SARIMA(0,1,1)(0,1,1)[7] ...")
m2 = SARIMAX(ts, order=(0,1,1), seasonal_order=(0,1,1,7),
             enforce_stationarity=False,
             enforce_invertibility=False).fit(disp=False)
print(m2.summary())

print("\nEstimation Modèle 3 : SARIMA(1,1,0)(1,1,0)[7] ...")
m3 = SARIMAX(ts, order=(1,1,0), seasonal_order=(1,1,0,7),
             enforce_stationarity=False,
             enforce_invertibility=False).fit(disp=False)
print(m3.summary())

# Tableau comparatif
comparison = pd.DataFrame({
    'Modèle'   : ['SARIMA(1,1,1)(1,1,1)[7]',
                  'SARIMA(0,1,1)(0,1,1)[7]',
                  'SARIMA(1,1,0)(1,1,0)[7]'],
    'AIC'      : [round(m1.aic,2), round(m2.aic,2), round(m3.aic,2)],
    'BIC'      : [round(m1.bic,2), round(m2.bic,2), round(m3.bic,2)],
    'Log-Vrais': [round(m1.llf,2), round(m2.llf,2), round(m3.llf,2)]
})
print("\n=== TABLEAU COMPARATIF ===")
print(comparison.to_string(index=False))

# ── Q2.6 Validation ────────────────────────────────────────
# Choisir le modèle avec le plus petit AIC
best = m1  # ← sera affiché après le tableau comparatif

residuals = best.resid

plt.figure(figsize=(14, 4))
plt.plot(residuals, color='orange', linewidth=0.7)
plt.axhline(0, color='black', linestyle='--')
plt.title("Résidus du modèle retenu")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 2, figsize=(14, 4))
plot_acf(residuals, lags=40, ax=axes[0])
axes[0].set_title("ACF des Résidus")
plot_pacf(residuals, lags=40, ax=axes[1])
axes[1].set_title("PACF des Résidus")
plt.tight_layout()
plt.show()

lb = acorr_ljungbox(residuals, lags=[7, 14, 21, 28], return_df=True)
print("\n=== TEST LJUNG-BOX ===")
print(lb)

# ── Q2.7 Prévisions ────────────────────────────────────────
forecast = best.get_forecast(steps=12)
pred = forecast.predicted_mean
ci = forecast.conf_int(alpha=0.05)

fc_df = pd.DataFrame({
    'Date'      : pred.index.strftime('%d/%m/%Y'),
    'Horizon h' : range(1, 13),
    'Prévision' : pred.values.round(2),
    'IC Inf 95%': ci.iloc[:,0].values.round(2),
    'IC Sup 95%': ci.iloc[:,1].values.round(2)
})
print("\n=== 12 PRÉVISIONS ===")
print(fc_df.to_string(index=False))

fig, ax = plt.subplots(figsize=(14, 6))
ts[-90:].plot(ax=ax, label='Historique', color='steelblue', linewidth=1.5)
pred.plot(ax=ax, label='Prévisions SARIMA', color='crimson',
          linewidth=2, marker='o', markersize=5)
ax.fill_between(ci.index, ci.iloc[:,0], ci.iloc[:,1],
                alpha=0.3, color='crimson', label='IC 95%')
ax.axvline(x=ts.index[-1], color='black', linestyle='--', label='Fin historique')
ax.set_title("Série historique + 12 Prévisions SARIMA", fontsize=13)
ax.set_xlabel("Date")
ax.set_ylabel("Ventes")
ax.legend()
plt.tight_layout()
plt.show()
