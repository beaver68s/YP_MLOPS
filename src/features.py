import pandas as pd


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Очищает данные: удаляет пропуски и аномалии.

    Аргументы:
        df (pd.DataFrame): Исходный датафрейм с данными, должен содержать колонку 'fare_amount'.

    Возвращает:
        pd.DataFrame: Очищенный датафрейм без пропусков и с положительными значениями 'fare_amount'.
    """
    df = df.copy()
    df = df.dropna()
    df = df[df["fare_amount"] > 0]
    return df


def add_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Добавляет временные признаки (час и день недели) на основе колонки 'pickup_datetime'.

    Аргументы:
        df (pd.DataFrame): Датафрейм с колонкой 'pickup_datetime' (строка или datetime).

    Возвращает:
        pd.DataFrame: Датафрейм с добавленными колонками 'hour' и 'day_of_week'.
    """
    if "pickup_datetime" in df.columns:
        df["pickup_datetime"] = pd.to_datetime(df["pickup_datetime"])
        df["hour"] = df["pickup_datetime"].dt.hour
        df["day_of_week"] = df["pickup_datetime"].dt.dayofweek
    return df
