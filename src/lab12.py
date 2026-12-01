import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from ucimlrepo import fetch_ucirepo

# Папка для сохранения графиков (корень проекта)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.abspath(os.path.join(BASE_DIR, ".."))


def main():
    # 1. Загрузка датасета Wine (id=109) из UCI ML Repository
    wine = fetch_ucirepo(id=109)
    X = wine.data.features
    y = wine.data.targets
    df = pd.concat([X, y], axis=1)

    # 2. Метаданные, структура и описательная статистика
    print("=== Метадані датасету ===")
    print(f"Назва: {wine.metadata['name']}")
    print(f"Кількість записів: {len(df)}, стовпців: {df.shape[1]}")

    print("\n=== Перші 5 рядків ===")
    print(df.head())

    print("\n=== Описова статистика ===")
    print(df.describe().round(2))

    # Настройка общего стиля графиков
    sns.set_theme(style="whitegrid")

    # 3. График 1: Гистограмма распределения содержания алкоголя
    plt.figure(figsize=(8, 5))
    sns.histplot(df["Alcohol"], bins=15, kde=True, color="#4C72B0")
    plt.title("Розподіл вмісту алкоголю у винах")
    plt.xlabel("Вміст алкоголю (%)")
    plt.ylabel("Кількість зразків")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "histogram.png"), dpi=150)
    plt.close()

    # 4. График 2: Диаграмма рассеяния (Alcohol vs Color_intensity по сортам)
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="Alcohol",
        y="Color_intensity",
        hue="class",
        palette="viridis",
        s=70
    )
    plt.title("Залежність інтенсивності кольору від вмісту алкоголю")
    plt.xlabel("Вміст алкоголю (%)")
    plt.ylabel("Інтенсивність кольору")
    plt.legend(title="Сорт (class)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "scatterplot.png"), dpi=150)
    plt.close()

    # 5. График 3: Ящик с усами (Box plot) для флавоноидов по сортам
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="class", y="Flavanoids", hue="class", palette="Set2", legend=False)
    plt.title("Розподіл рівня флавоноїдів за сортами вина")
    plt.xlabel("Сорт вина (class)")
    plt.ylabel("Флавоноїди")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "boxplot.png"), dpi=150)
    plt.close()

    # 6. График 4: Тепловая карта корреляций основных признаков
    cols = ["Alcohol", "Malicacid", "Total_phenols", "Flavanoids", "Color_intensity", "Hue", "Proline"]
    plt.figure(figsize=(9, 7))
    sns.heatmap(df[cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", linewidths=0.5)
    plt.title("Теплова карта кореляцій основних ознак вина")
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "heatmap.png"), dpi=150)
    plt.close()

    print(f"\nУсі 4 графіки успішно збережено у папку: {OUT_DIR}")


if __name__ == "__main__":
    main()