import pandas as pd
import numpy as np
import pickle
from opera import Mixture
from sklearn.metrics import mean_absolute_error, mean_squared_error

items = ["ar1", "trend_season", "regime"]

# Наш собственный Hedge
def hedge(experts, y_true, eta=0.1):
    T, M = experts.shape
    p = np.ones(M) / M
    preds = np.zeros(T)
    losses = np.zeros(M)
    weights_history = np.zeros((T, M))
    for t in range(T):
        weights_history[t] = p
        preds[t] = np.sum(p * experts[t])
        loss = (y_true[t] - experts[t]) ** 2
        losses += loss
        p = np.exp(-eta * losses)
        p = p / p.sum()
    return preds, weights_history

results = {}

# Загружаем backtest-прогнозы один раз (для AutoGluon_Ensemble)
with open("../backtest_predictions.pkl", "rb") as f:
    bt = pickle.load(f)

for item in items:
    print(f"\n===== {item} =====")

    experts_df = pd.read_csv(f"../results/backtest/experts_{item}.csv", index_col=0, parse_dates=True)
    y_true = pd.read_csv(f"../results/backtest/target_{item}.csv", index_col=0, parse_dates=True).iloc[:, 0]

    experts = experts_df.values          # (72, 7)
    y = y_true.values                    # (72,)

    item_results = {}

    # --- 1. Каждый эксперт отдельно ---
    for m, name in enumerate(experts_df.columns):
        item_results[name] = {
            "MAE": mean_absolute_error(y, experts[:, m]),
            "RMSE": np.sqrt(mean_squared_error(y, experts[:, m]))
        }

    # --- 2. Простое среднее ---
    equal = experts.mean(axis=1)
    item_results["EqualWeight"] = {
        "MAE": mean_absolute_error(y, equal),
        "RMSE": np.sqrt(mean_squared_error(y, equal))
    }

    # --- 3. Hedge с перебором eta ---
    for eta in [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]:
        hedge_preds, hedge_w = hedge(experts, y, eta=eta)
        item_results[f"Hedge_eta{eta}"] = {
            "MAE": mean_absolute_error(y, hedge_preds),
            "RMSE": np.sqrt(mean_squared_error(y, hedge_preds))
        }
        # Веса сохраняем только для одного eta, чтобы не засорять папку
        if eta == 0.5:
            pd.DataFrame(hedge_w, index=experts_df.index,
                         columns=experts_df.columns).to_csv(
                f"../results/backtest/weights_{item}_Hedge_eta{eta}.csv")

    # --- 4. opera: MLpol, BOA, MLprod ---
    for model_name in ["MLpol", "BOA", "MLprod"]:
        try:
            mix = Mixture(
                y=y_true,
                experts=experts_df,
                model=model_name,
                loss_type="mse",
                loss_gradient=False,
            )
            preds = mix.predictions
            item_results[model_name] = {
                "MAE": mean_absolute_error(y, preds),
                "RMSE": np.sqrt(mean_squared_error(y, preds))
            }
            # Сохраняем веса, если доступны
            for attr in ["weights", "coefficients"]:
                if hasattr(mix, attr):
                    w = getattr(mix, attr)
                    pd.DataFrame(w, index=experts_df.index,
                                 columns=experts_df.columns).to_csv(
                        f"../results/backtest/weights_{item}_{model_name}.csv")
                    break
        except Exception as e:
            print(f"  opera {model_name} упал: {e}")

    # --- 5. AutoGluon WeightedEnsemble ---
    ag_frames = []
    for window_df in bt["WeightedEnsemble"]:
        ag_frames.append(window_df.loc[item]["mean"])
    ag_preds = pd.concat(ag_frames).reindex(experts_df.index).values
    item_results["AutoGluon_Ensemble"] = {
        "MAE": mean_absolute_error(y, ag_preds),
        "RMSE": np.sqrt(mean_squared_error(y, ag_preds))
    }

    results[item] = item_results

    # Вывод таблицей
    df_res = pd.DataFrame(item_results).T.sort_values("MAE")
    print(df_res.round(4))

# Сохраняем всё
with open("../results/backtest/results.pkl", "wb") as f:
    pickle.dump(results, f)

print("\nГотово. Результаты в results.pkl")