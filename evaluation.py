"""
Первичный анализ данных, реализация метрики NDCG@10 и базовое решение.

Скрипт выполняет три задачи:
1. Выводит общую информацию о данных (размеры, распределение целевой переменной).
2. Реализует метрику NDCG@10 и оценивает на train базовый ранжирующий признак pctr.
3. Формирует базовый файл решения, в котором score = pctr.
"""

import numpy as np
import pandas as pd

# Пути к файлам
TRAIN_PATH = "train.csv.gz"
TEST_PATH = "test.csv.gz"
SAMPLE_PATH = "sample_submission.csv"
OUTPUT_PATH = "submission_baseline.csv"

TOP_K = 10  # глубина оценки метрики


def ndcg_at_k(df, score_col, k=TOP_K):
    """
    Рассчитывает средний NDCG@k по выдачам.

    Выдачи без целевых действий (target == 0 для всех объявлений)
    исключаются из расчёта
    """
    values = []

    for _, group in df.groupby("search_id"):
        if group["target"].max() <= 0:
            continue

        # Сортировка по убыванию score; при равенстве - по возрастанию item_id (как строки)
        ranked = group.assign(_id=group["item_id"].astype(str)).sort_values(
            [score_col, "_id"], ascending=[False, True]
        )

        # Фактический DCG для первых k позиций
        gains = ranked["target"].values[:k]
        dcg = (gains / np.log2(np.arange(2, len(gains) + 2))).sum()

        # Идеальный DCG: объявления упорядочены по убыванию target
        ideal_gains = np.sort(group["target"].values)[::-1][:k]
        idcg = (ideal_gains / np.log2(np.arange(2, len(ideal_gains) + 2))).sum()

        values.append(dcg / idcg)

    return np.mean(values)


def main():
    # Загрузка данных
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sample = pd.read_csv(SAMPLE_PATH)

    # Общая информация о данных
    print("Размеры (train, test, sample):", train.shape, test.shape, sample.shape)
    print(train.head())

    print("\nРаспределение целевой переменной:")
    print(train["target"].value_counts())

    print("\nКоличество объявлений в выдаче:")
    print(train.groupby("search_id").size().describe())

    # Оценка базового признака pctr на обучающей выборке
    print("\nNDCG@10 для score = pctr на train:", ndcg_at_k(train, "pctr"))

    # Формирование базового решения: score = pctr
    submission = sample[["search_id", "item_id"]].merge(
        test[["search_id", "item_id", "pctr"]],
        on=["search_id", "item_id"],
        how="left",
    )

    missing = submission["pctr"].isna().sum()
    print(f"\nПар без значения pctr: {missing}")

    submission["score"] = submission["pctr"].fillna(0)
    submission[["search_id", "item_id", "score"]].to_csv(OUTPUT_PATH, index=False)
    print(f"Файл сохранён: {OUTPUT_PATH}, строк: {len(submission)} (в шаблоне: {len(sample)})")


if __name__ == "__main__":
    main()