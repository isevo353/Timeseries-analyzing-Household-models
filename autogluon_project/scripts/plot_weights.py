import pandas as pd
import matplotlib.pyplot as plt
import glob
import os

# Ищем файлы с весами в правильных папках
weight_files = sorted(glob.glob("../results/backtest/weights_*.csv") + 
                      glob.glob("../results/external/weights_*.csv"))

if not weight_files:
    print("Нет файлов weights_*.csv. Сначала запусти run_aggregators.py и run_aggregators_test.py")
else:
    for file in weight_files:
        df = pd.read_csv(file, index_col=0, parse_dates=True)

        # Берем только имя файла, отбрасывая путь
        filename = os.path.basename(file).replace(".csv", "")
        
        # Парсим имя файла: weights_<item>_<method> или weights_test_<item>_<method>
        if filename.startswith("weights_test_"):
            parts = filename.replace("weights_test_", "").split("_", 1)
            split = "external"
            item, method = parts[0], parts[1]
        else:
            parts = filename.replace("weights_", "").split("_", 1)
            split = "backtest"
            item, method = parts[0], parts[1]

        plt.figure(figsize=(12, 5))
        for col in df.columns:
            plt.plot(df.index, df[col], label=col, linewidth=2)

        # Вертикальная линия в момент смены режима (36-й час для backtest)
        if item == "regime" and len(df) >= 37:
            switch_time = df.index[36]
            plt.axvline(x=switch_time, color="red", linestyle="--",
                        alpha=0.7, label="Смена режима")

        plt.title(f"Веса: {method} | ряд {item} | {split}")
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
            
        plt.savefig(out_name, dpi=120)
        plt.close()
        print(f"Сохранено: {out_name}")

print("\nГотово. Все графики разложены по папкам results/.../plots/")