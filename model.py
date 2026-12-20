"""
Ранжирование объявлений в поиске.

Скрипт обучает LightGBM (lambdarank) на train, усредняет несколько моделей
с разными seed и сохраняет прогноз для test в формате search_id,item_id,score.
После него нужно упаковать файл через pack_submission.py.
"""

import re

import lightgbm as lgb
import numpy as np
import pandas as pd

# настройки
TRAIN_PATH = "train.csv.gz"
TEST_PATH = "test.csv.gz"
SAMPLE_PATH = "sample_submission.csv"
OUTPUT_PATH = "submission_seeds.csv"

N_SEEDS = 5          # сколько моделей усредняем
N_TREES = 85         # число деревьев (подобрано по early stopping на холдауте)

# Колонки, которые не подаём в модель:
# идентификаторы, сырой текст, метка, день (в test другой период)
# и location_id (слишком много уникальных значений, риск переобучения)
DROP_COLS = ["search_id", "item_id", "target", "query", "title", "day", "location_id"]


def tokenize(text):
    """Разбивает строку на множество слов в нижнем регистре."""
    if not isinstance(text, str):
        return set()
    return set(re.findall(r"\w+", text.lower()))


def make_features(df):
    """Добавляет текстовые признаки и признаки относительно других объявлений в выдаче."""
    df = df.copy()

    # текстовые признаки
    title = df["title"].fillna("")
    df["title_missing"] = df["title"].isna().astype(int)
    # маркер [скрыто] означает, что из заголовка удалили контактные данные
    df["title_hidden"] = title.str.contains(r"\[скрыто\]", regex=True).astype(int)
    df["title_len"] = title.str.len()

    # сколько слов запроса встречается в заголовке
    query_words = df["query"].map(tokenize)
    title_words = df["title"].map(tokenize)
    overlap = np.array([len(q & t) for q, t in zip(query_words, title_words)])
    df["q_overlap_cnt"] = overlap
    df["q_overlap_frac"] = overlap / np.maximum(query_words.map(len).values, 1)

    # признаки внутри выдачи
    # одно и то же значение pctr или цены по-разному важно на разных страницах,
    # поэтому сравниваем объявление с остальными в той же выдаче
    g = df.groupby("search_id")
    df["n_ads"] = g["item_id"].transform("size")
    df["price_rank"] = g["price"].rank(pct=True)
    df["price_vs_med"] = df["price"] / g["price"].transform("median")
    df["age_rank"] = g["item_age_days"].rank(pct=True)
    df["pctr_rank"] = g["pctr"].rank(ascending=False)
    df["pctr_minus_max"] = df["pctr"] - g["pctr"].transform("max")
    df["pctr_over_mean"] = df["pctr"] / (g["pctr"].transform("mean") + 1e-9)
    df["hidden_share"] = g["title_hidden"].transform("mean")
    df["overlap_rank"] = g["q_overlap_frac"].rank(ascending=False)

    return df


def group_sizes(df):
    """Размеры выдач по порядку: LightGBM нужно знать, какие строки относятся к одной выдаче."""
    return df.groupby("search_id", sort=False).size().values


def main():
    # загрузка данных
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    sample = pd.read_csv(SAMPLE_PATH)[["search_id", "item_id"]]

    # признаки
    # train сортируем по search_id, чтобы строки одной выдачи шли подряд
    train = make_features(train).sort_values("search_id").reset_index(drop=True)
    test = make_features(test)

    # Признаки "часов с последнего просмотра" исключаем: в test история
    # заканчивается раньше периода показа, и эти значения сильно отличаются
    # от train (в среднем 38 против 80 часов)
    features = [
        c for c in train.columns
        if c not in DROP_COLS and "hours_since" not in c
    ]
    print(f"Признаков: {len(features)}")
    print(features)

    # обучение нескольких моделей
    groups = group_sizes(train)
    scores = np.zeros(len(test))

    for seed in range(N_SEEDS):
        model = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=N_TREES,
            learning_rate=0.05,
            num_leaves=31,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            label_gain=[0, 1, 2, 3],  # контакт (3) весит втрое больше открытия (1)
            random_state=seed,
            verbose=-1,
        )
        model.fit(train[features], train["target"], group=groups)
        scores += model.predict(test[features])
        print(f"Модель {seed + 1}/{N_SEEDS} обучена")

    # усредняем чтобы результат меньше зависел от случайности
    test["score"] = scores / N_SEEDS

    # сохранение ответа
    # берём ровно те пары, что в sample_submission
    result = sample.merge(
        test[["search_id", "item_id", "score"]],
        on=["search_id", "item_id"],
        how="left",
    )
    assert len(result) == len(sample), "Не совпало число строк"
    assert result["score"].notna().all(), "Есть пары без скора"
    assert np.isfinite(result["score"]).all(), "В скорах есть inf"

    result.to_csv(OUTPUT_PATH, index=False)
    print(f"Сохранено: {OUTPUT_PATH}, строк: {len(result)}")


if __name__ == "__main__":
    main()