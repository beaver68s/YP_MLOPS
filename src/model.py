from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GridSearchCV
from typing import Any, Dict

class TaxiFareModel:
    """
    Класс-обёртка для модели RandomForestRegressor с подбором гиперпараметров.
    """
    def __init__(self, random_state: int = 42):
        self.random_state = random_state
        self.model = None
        self.best_params_: Dict = {}

    def fit(self, X, y) -> None:
        """
        Подбирает гиперпараметры и обучает модель.
        """
        param_grid = {
            "n_estimators": [50, 100],
            "max_depth": [5, 10, None]
        }
        base_model = RandomForestRegressor(random_state=self.random_state)
        grid = GridSearchCV(base_model, param_grid, cv=3, n_jobs=-1, scoring="r2")
        grid.fit(X, y)
        self.model = grid.best_estimator_
        self.best_params_ = grid.best_params_

    def predict(self, X) -> Any:
        return self.model.predict(X)