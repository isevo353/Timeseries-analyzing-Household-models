import pickle
import pandas as pd
from autogluon.timeseries import TimeSeriesPredictor

predictor = TimeSeriesPredictor.load("../models/autogluon_models")
model_names = predictor.model_names()
print("Модели:", model_names)

# Ключевое изменение: не передавайте num_val_windows
backtest_preds = predictor.backtest_predictions(model=model_names)

# targets также вызываются без параметров
backtest_targets = predictor.backtest_targets()

with open("../backtest_predictions.pkl", "wb") as f:
    pickle.dump(backtest_preds, f)
with open("backtest_targets.pkl", "wb") as f:
    pickle.dump(backtest_targets, f)

# Проверяем структуру
for name in model_names[:2]:
    print(f"\n--- {name} ---")
    print(type(backtest_preds[name]))
    print(backtest_preds[name])

print("\n--- targets ---")
print(type(backtest_targets))
print(backtest_targets[0].head())