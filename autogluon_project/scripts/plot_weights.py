import pandas as pd
import matplotlib.pyplot as plt
import glob
import os
import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--external-only",
    action="store_true",
    help="Построить графики только для внешнего теста.",
)
args = parser.parse_args()

weight_patterns = ["../results/external/weights_*.csv"]
if not args.external_only:
    weight_patterns.insert(0, "../results/backtest/weights_*.csv")
weight_files = sorted(
    file for pattern in weight_patterns for file in glob.glob(pattern)
)

if not weight_files:
    print("Нет файлов weights_*.csv. Сначала запусти run_aggregators.py и run_aggregators_test.py")
else:
    items = ["ar1", "trend_season", "regime"]
    regime_data = pd.read_csv("../data/synthetic_data.csv", parse_dates=["timestamp"])
    regime_data = regime_data[regime_data["item_id"] == "regime"].sort_values("timestamp")
    # t <= N - 72 остаётся в первом режиме; первый шаг второго режима — N - 71.
    regime_switch_time = regime_data["timestamp"].iloc[-71]

    external_regime = pd.read_csv("../data/test.csv", parse_dates=["timestamp"])
    external_regime = external_regime[external_regime["item_id"] == "regime"].sort_values("timestamp")

    for file in weight_files:
        df = pd.read_csv(file, index_col=0, parse_dates=True)

        # Берем только имя файла, отбрасывая путь
        filename = os.path.basename(file).replace(".csv", "")
        
        # Парсим имя файла: weights_<item>_<method> или weights_test_<item>_<method>
        if filename.startswith("weights_test_"):
            remainder = filename.removeprefix("weights_test_")
            split = "external"
        else:
            remainder = filename.removeprefix("weights_")
            split = "backtest"
        item = next(
            (candidate for candidate in items if remainder.startswith(f"{candidate}_")),
            None,
        )
        if item is None:
            print(f"Пропускаем файл с неизвестным рядом: {filename}")
            continue
        method = remainder[len(item) + 1:]

        plt.figure(figsize=(12, 5))

        # На внешнем графике веса относятся только к последним 24 часам 168-часового test-блока.
        if split == "external" and item == "regime":
            plt.axvspan(
                df.index[0], df.index[-1],
                color="gray", alpha=0.12,
                label="Окно весов (последние 24 ч)",
            )
            plt.axvline(
                x=regime_switch_time, color="red", linestyle="--",
                alpha=0.8, zorder=4, label="Фактическая смена режима",
            )
            plt.xlim(regime_switch_time, external_regime["timestamp"].iloc[-1])

        for col in df.columns:
            plt.plot(df.index, df[col], label=col, linewidth=2)

        plt.title(f"Веса: {method} | ряд {item} | {split}")
        if split == "external" and item == "regime":
            plt.xlabel("Время (от смены режима до конца test-блока; веса показаны для последних 24 ч)")
        else:
            plt.xlabel("Время")
        plt.ylabel("Вес эксперта")
        plt.legend(loc="upper right", fontsize=8)
        plt.grid(alpha=0.3)
        plt.tight_layout()

        # Сохраняем в нужную папку (plots)
        if split == "backtest":
            out_name = f"../results/backtest/plots/plot_{split}_{item}_{method}.png"
        else:
            out_name = f"../results/external/plots/plot_{split}_{item}_{method}.png"
        os.makedirs(os.path.dirname(out_name), exist_ok=True)
        plt.savefig(out_name, dpi=120)
        plt.close()
        print(f"Сохранено: {out_name}")

print("\nГотово. Все графики разложены по папкам results/.../plots/")