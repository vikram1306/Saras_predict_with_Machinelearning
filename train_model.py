import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from pathlib import Path
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent


def fit_model():
    df = pd.read_csv(ROOT / "gold_churn_data.csv")

    # Create X and y
    X = df.drop("Churn", axis=1)
    y = df["Churn"].map({
        "Yes": 1,
        "No": 0
    })

    # Remove columns that are not model features
    X = X.drop(
        columns=["customerID", "Unnamed: 0"],
        errors="ignore"
    )

    # Convert TotalCharges to numeric
    X["TotalCharges"] = pd.to_numeric(
        X["TotalCharges"],
        errors="coerce"
    )

    # Identify columns
    categorical_cols = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    numerical_cols = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()


    # Create preprocessing pipeline
    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                SimpleImputer(strategy="mean"),
                numerical_cols
            ),
            (
                "cat",
                Pipeline([
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="most_frequent"
                        )
                    ),
                    (
                        "onehot",
                        OneHotEncoder(
                            handle_unknown="ignore",
                            sparse_output=False
                        )
                    )
                ]),
                categorical_cols
            )
        ]
    )


    # Transform training data
    X_transformed = preprocessor.fit_transform(X)


    # Train model
    model = LogisticRegression(
        max_iter=2000,
        random_state=42
    )

    with threadpool_limits(limits=2):
        model.fit(X_transformed, y)
    return model, preprocessor


if __name__ == "__main__":
    model, preprocessor = fit_model()
    joblib.dump(model, ROOT / "app/model.pkl")
    joblib.dump(preprocessor, ROOT / "app/transformer.pkl")
    print("Saved model and transformer in app/")
