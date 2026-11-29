import pickle
import pandas as pd

with open("../results/backtest/results.pkl", "rb") as f:
    results_bt = pickle.load(f)
with open("../results/external/results_test.pkl", "rb") as f:
    results_ext = pickle.load(f)

items = ["ar1", "trend_season", "regime"]

for item in items:
    print(f"\n{'='*60}")
    print(f"  {item}: backtest (72ч) vs external (24ч)")
    print(f"{'='*60}")

    bt = pd.DataFrame(results_bt[item]).T[["MAE", "RMSE"]]
    bt.columns = ["MAE_bt", "RMSE_bt"]

    ext = pd.DataFrame(results_ext[item]).T[["MAE", "RMSE"]]
    ext.columns = ["MAE_ext", "RMSE_ext"]

    merged = bt.join(ext, how="outer")
    merged["Δ_MAE_%"] = ((merged["MAE_ext"] - merged["MAE_bt"]) / merged["MAE_bt"] * 100).round(1)

    # Сортируем по external MAE
    merged = merged.sort_values("MAE_ext")
    print(merged.round(4))

    # Сохраняем в CSV
    merged.to_csv(f"../results/backtest/compare_{item}.csv")
    print(f"\nСохранено: compare_{item}.csv")

print("\nГотово.")