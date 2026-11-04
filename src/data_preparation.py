import pandas as pd

def load_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def prepare_features(df: pd.DataFrame, target_column: str = "Churn"):
    df = df.copy()

    # Цільова змінна
    y = df[target_column].copy()

    # Перетворюємо Churn: No -> 0, Yes -> 1
    y = y.replace({
        "No": 0,
        "Yes": 1
    })

    if y.isna().any():
        raise ValueError(
            "У колонці Churn є порожні або невідомі значення."
        )

    y = y.astype(int)

    # Видаляємо цільову змінну та ідентифікатор клієнта
    X = df.drop(columns=[target_column])

    if "customerID" in X.columns:
        X = X.drop(columns=["customerID"])

    # Перетворюємо TotalCharges на числовий тип
    if "TotalCharges" in X.columns:
        X["TotalCharges"] = pd.to_numeric(
            X["TotalCharges"],
            errors="coerce"
        )

    return X, y
