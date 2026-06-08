from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV

from src.feature_engineering import build_preprocessor

def train_logistic_regression(X_train, y_train):
    preprocessor = build_preprocessor()

    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('classifier', LogisticRegression(max_iter=500))
    ])

    param_grid = {
        'classifier__C': [0.1, 1, 10],
        'classifier__solver': ['lbfgs', 'saga']
    }

    grid = GridSearchCV(
        pipeline,
        param_grid,
        cv=3,
        scoring='accuracy',
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    return grid.best_estimator_