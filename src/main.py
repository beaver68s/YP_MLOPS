import json
import sklearn
from src.data import load_data, split_data
from src.features import preprocess_data, add_time_features
from src.model import TaxiFareModel

DATA_PATH = "data/main.csv"
METRICS_PATH = "metrics.json"


def main():
    """
    Основная точка входа: загружает данные, обрабатывает их, обучает модель,
    оценивает качество и сохраняет метрики.
    """
    # Загрузка и обработка данных
    data = load_data(DATA_PATH)
    data = preprocess_data(data)
    data = add_time_features(data)
    X_train, X_test, y_train, y_test = split_data(data)

    # Обучение модели
    model = TaxiFareModel(random_state=42)
    model.fit(X_train, y_train)
    score = model.model.score(X_test, y_test)
    print(f"R²: {score:.3f}")

    # Сохранение метрик
    with open(METRICS_PATH, "w") as f:
        json.dump(
            {
                "r2_score": score,
                "data_path": DATA_PATH,
                "random_state": 42,
                "model_params": model.best_params_,
                "sklearn_version": sklearn.__version__,
            },
            f,
            indent=2,
        )

    print(f"R²: {score:.3f}")
    print(f"Best params: {model.best_params_}")

if __name__ == "__main__":
    main()
