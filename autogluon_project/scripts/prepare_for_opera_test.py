import pickle
import pandas as pd

with open("../results/external/test_predictions.pkl", "rb") as f:
    test_preds = pickle.load(f)
with open("../results/external/test_tail_targets.pkl", "rb") as f:
    test_tail = pickle.load(f)

model_names = ['SeasonalNaive', 'RecursiveTabular', 'DirectTabular',
               'ETS', 'Theta', 'Chronos2', 'Toto2']

items = ["ar1", "trend_season", "regime"]

for item in items:
    print(f"\n===== {item} =====")

    expert_series = {}
    for model in model_names:
        pred = test_preds[model]
        sub = pred.loc[item]
        expert_series[model] = sub["mean"]

    experts_df = pd.DataFrame(expert_series)
    experts_df.index.name = "timestamp"
    print("Форма экспертов:", experts_df.shape)

    # Истина: последние 24 часа из test.csv
    true_series = test_tail[test_tail["item_id"] == item].set_index("timestamp")["target"]
    y_true = true_series.reindex(experts_df.index)

    print("Пропусков в y_true:", y_true.isna().sum())
    if y_true.isna().sum() > 0:
        print("!!! Не сошлось, пропуски:")
        print(y_true[y_true.isna()].head())
        continue

    experts_df.to_csv(f"../results/external/experts_test_{item}.csv")
    y_true.to_csv(f"../results/external/target_test_{item}.csv")
    print(f"Сохранено: experts_test_{item}.csv, target_test_{item}.csv")