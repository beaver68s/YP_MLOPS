import pandas as pd
from typing import Tuple
from sklearn.model_selection import train_test_split


def load_data(path: str) -> pd.DataFrame:
    """
    Загружает датасет из CSV-файла.

    Аргументы:
        path (str): Путь к CSV-файлу с данными.

    Возвращает:
        pd.DataFrame: Датафрейм с загруженными данными.
    """
    return pd.read_csv(path)


def split_data(
    data: pd.DataFrame, test_size: float = 0.2, random_state: int = 42
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """
    Делит данные на обучающую и тестовую выборки.

    Аргументы:
        data (pd.DataFrame): Датафрейм с исходными данными, должен содержать колонку 'fare_amount'.
        test_size (float, optional): Доля тестовой выборки. По умолчанию 0.2.
        random_state (int, optional): Фиксированное значение random_state для воспроизводимости. По умолчанию 42.

    Возвращает:
        Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
            X_train (pd.DataFrame): Признаки для обучения.
            X_test (pd.DataFrame): Признаки для теста.
            y_train (pd.Series): Целевая переменная для обучения.
            y_test (pd.Series): Целевая переменная для теста.
    """
    features = data.drop("fare_amount", axis=1)
    target = data["fare_amount"]
    return train_test_split(
        features, target, test_size=test_size, random_state=random_state
    )
