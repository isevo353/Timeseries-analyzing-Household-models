import pickle
import pandas as pd
from autogluon.timeseries import TimeSeriesPredictor, TimeSeriesDataFrame

predictor = TimeSeriesPredictor.load("../models/autogluon_models")

model_names = ['SeasonalNaive', 'RecursiveTabular', 'DirectTabular',
               'ETS', 'Theta', 'Chronos2', 'Toto2', 'WeightedEnsemble']

test_df = pd.read_csv("../data/test.csv", parse_dates=["timestamp"])

TEST_HOURS = 24

# Берём test.csv БЕЗ последних 24 часов — это история для predict
history_parts = []
target_parts = []
for item in test_df["item_id"].unique():
    sub = test_df[test_df["item_id"] == item].sort_values("timestamp")
    history_parts.append(sub.iloc[:-TEST_HOURS])   # всё, кроме последних 24
    target_parts.append(sub.iloc[-TEST_HOURS:])    # последние 24 — истина

history_df = pd.concat(history_parts)
target_df = pd.concat(target_parts)

history_data = TimeSeriesDataFrame.from_data_frame(
    history_df, id_column="item_id", timestamp_column="timestamp"
)

test_preds = {}
for model in model_names:
    print(f"Прогноз: {model}")
    pred = predictor.predict(history_data, model=model)
    test_preds[model] = pred

with open("../results/external/test_predictions.pkl", "wb") as f:
    pickle.dump(test_preds, f)

with open("../results/external/test_tail_targets.pkl", "wb") as f:
    pickle.dump(target_df, f)

print("Сохранено. Прогнозы на последние 24 часа test.csv.")