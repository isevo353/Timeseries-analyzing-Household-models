from autogluon.timeseries import TimeSeriesPredictor, TimeSeriesDataFrame
import pandas as pd

MODEL_HYPERPARAMETERS = {
    "SeasonalNaive": {},
    "RecursiveTabular": {},
    "DirectTabular": {},
    "ETS": {},
    "Theta": {},
}

train_df = pd.read_csv("../data/train.csv", parse_dates=["timestamp"])

train_data = TimeSeriesDataFrame.from_data_frame(
    train_df,
    id_column="item_id",
    timestamp_column="timestamp"
)

predictor = TimeSeriesPredictor(
    prediction_length=24,       # горизонт: сутки вперёд
    target="target",
    eval_metric="MAE",
    path="../models/autogluon_models"
).fit(
    train_data,
    presets="medium_quality",
    hyperparameters=MODEL_HYPERPARAMETERS,
    num_val_windows=3           # 3 окна backtesting
)

print("Обученные модели:")
for name in predictor.model_names():
    print(" -", name)

print("\nЛучшая модель:", predictor.model_best)