import pandas as pd
from src.data_preparation import prepare_features


def test_prepare_features_returns_x_and_y():
    df = pd.DataFrame({
        "gender": ["Female", "Male"],
        "tenure": [1, 10],
        "MonthlyCharges": [50.0, 80.0],
        "Churn": ["Yes", "No"],
    })
    X, y = prepare_features(df)
    assert len(X) == 2
    assert list(y) == [1, 0]