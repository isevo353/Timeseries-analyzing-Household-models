import numpy as np
import pandas as pd

np.random.seed(42)
N = 2000  # длина каждого ряда

# 1. AR(1) — стационарный (СДЕЛАЛИ СИГНАЛ СИЛЬНЕЕ ШУМА)
phi = 0.8                 # Было 0.6, сделали зависимость сильнее
noise = np.random.normal(0, 0.3, N) # Было 1.0, шум уменьшили в 3 раза!
ar1 = np.zeros(N)
ar1[0] = noise[0]
for t in range(1, N):
    ar1[t] = phi * ar1[t-1] + noise[t]

# 2. Тренд + сезонность (оставляем как было, тут хороший сигнал)
t = np.arange(N)
trend_season = (0.01 * t +
                2 * np.sin(2 * np.pi * t / 24) +
                1 * np.sin(2 * np.pi * t / 168) +
                np.random.normal(0, 0.5, N))

# 3. Смена режима (уменьшили шум, чтобы переход было видно)
tau = N - 72          
phi1, phi2 = 0.8, -0.3
regime = np.zeros(N)
regime[0] = np.random.normal(0, 0.5)
for t in range(1, N):
    if t <= tau:
        regime[t] = phi1 * regime[t-1] + np.random.normal(0, 0.5) # Шум 0.5 вместо 1.0
    else:
        regime[t] = phi2 * regime[t-1] + np.random.normal(0, 0.5) # Шум 0.5 вместо 1.0

def make_df(series, name):
    return pd.DataFrame({
        "item_id": name,
        "timestamp": pd.date_range("2020-01-01", periods=N, freq="h"),
        "target": series
    })

df = pd.concat([
    make_df(ar1, "ar1"),
    make_df(trend_season, "trend_season"),
    make_df(regime, "regime")
])

df.to_csv("../data/synthetic_data.csv", index=False)
print("Готово:", len(df), "строк.")
print("Данные перезаписаны с нормальным соотношением сигнал/шум.")