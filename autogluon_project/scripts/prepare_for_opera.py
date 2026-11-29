import pickle
import pandas as pd
import numpy as np

with open("../backtest_predictions.pkl", "rb") as f:
    backtest_preds = pickle.load(f)

model_names = ['SeasonalNaive', 'RecursiveTabular', 'DirectTabular',
               'ETS', 'Theta', 'Chronos2', 'Toto2']

# Истина лежит в train.csv — на тех же датах, что и валидационные окна
train_df = pd.read_csv("../data/train.csv", parse_dates=["timestamp"])

items = ["ar1", "trend_season", "regime"]

for item in items:
    print(f"\n===== {item} =====")

    # Склеиваем 3 окна прогнозов (72 часа)
    expert_series = {}
    for model in model_names:
        frames = []
        for window_df in backtest_preds[model]:
            sub = window_df.loc[item]
            frames.append(sub["mean"])
        expert_series[model] = pd.concat(frames)

    experts_df = pd.DataFrame(expert_series)
    experts_df.index.name = "timestamp"
    print("Форма экспертов:", experts_df.shape)

    # Истина из train.csv на тех же timestamp
    train_item = train_df[train_df["item_id"] == item].set_index("timestamp")["target"]
    y_true = train_item.reindex(experts_df.index)

    n_missing = y_true.isna().sum()
    print("Пропусков в y_true:", n_missing)
    if n_missing > 0:
        print("Не сошлось, вот пропуски:")
        print(y_true[y_true.isna()].head())
        continue

    print("y_true: min=%.3f max=%.3f mean=%.3f" % (y_true.min(), y_true.max(), y_true.mean()))

    experts_df.to_csv(f"../results/backtest/experts_{item}.csv")
    y_true.to_csv(f"../results/backtest/target_{item}.csv")
    print(f"Сохранено: experts_{item}.csv, target_{item}.csv")