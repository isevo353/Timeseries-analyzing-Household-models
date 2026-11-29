import pandas as pd
import numpy as np
import pickle
from opera import Mixture
from sklearn.metrics import mean_absolute_error, mean_squared_error

items = ["ar1", "trend_season", "regime"]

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

with open("../results/external/test_predictions.pkl", "rb") as f:
    test_preds = pickle.load(f)

results = {}

for item in items:
    print(f"\n===== {item} =====")

    experts_df = pd.read_csv(f"../results/external/experts_test_{item}.csv", index_col=0, parse_dates=True)
    y_true = pd.read_csv(f"../results/external/target_test_{item}.csv", index_col=0, parse_dates=True).iloc[:, 0]

    experts = experts_df.values
    y = y_true.values

    item_results = {}

    for m, name in enumerate(experts_df.columns):
        item_results[name] = {
            "MAE": mean_absolute_error(y, experts[:, m]),
            "RMSE": np.sqrt(mean_squared_error(y, experts[:, m]))
        }

    equal = experts.mean(axis=1)
    item_results["EqualWeight"] = {
        "MAE": mean_absolute_error(y, equal),
        "RMSE": np.sqrt(mean_squared_error(y, equal))
    }

    # --- Hedge с сохранением весов ---
    for eta in [0.01, 0.05, 0.1, 0.5, 1.0, 2.0]:
        hedge_preds, hedge_w = hedge(experts, y, eta=eta)
        item_results[f"Hedge_eta{eta}"] = {
            "MAE": mean_absolute_error(y, hedge_preds),
            "RMSE": np.sqrt(mean_squared_error(y, hedge_preds))
        }
        # Сохраняем веса только для eta=2.0 — лучший на внешнем тесте
        if eta == 2.0:
            pd.DataFrame(
                hedge_w, index=experts_df.index, columns=experts_df.columns
            ).to_csv(f"../results/external/weights_test_{item}_Hedge_eta{eta}.csv")

    # --- opera с сохранением весов ---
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
            # Сохраняем веса
            for attr in ["weights", "coefficients"]:
                if hasattr(mix, attr):
                    w = getattr(mix, attr)
                    pd.DataFrame(
                        w, index=experts_df.index, columns=experts_df.columns
                    ).to_csv(f"../results/external/weights_test_{item}_{model_name}.csv")
                    break
        except Exception as e:
            print(f"  opera {model_name} упал: {e}")
    # AutoGluon Ensemble на внешнем тесте
    ag_pred = test_preds["WeightedEnsemble"].loc[item]["mean"]
    ag_pred = ag_pred.reindex(experts_df.index).values
    item_results["AutoGluon_Ensemble"] = {
        "MAE": mean_absolute_error(y, ag_pred),
        "RMSE": np.sqrt(mean_squared_error(y, ag_pred))
    }

    results[item] = item_results
    df_res = pd.DataFrame(item_results).T.sort_values("MAE")
    print(df_res.round(4))

with open("../results/external/results_test.pkl", "wb") as f:
    pickle.dump(results, f)

print("\nГотово. Результаты в results_test.pkl")