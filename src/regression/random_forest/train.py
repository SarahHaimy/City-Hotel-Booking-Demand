import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.regression.linear_regression.features import TARGET
from src.regression.linear_regression.linear_regression import load_split
from src.regression.random_forest.model import TUNED_PARAMS, build_pipeline


def main():
    train = load_split("train")
    val = load_split("val")

    X_train = train.drop(columns=[TARGET])
    y_train = train[TARGET]
    X_val = val.drop(columns=[TARGET])
    y_val = val[TARGET]

    model = build_pipeline(TUNED_PARAMS)
    model.fit(X_train, y_train)

    for name, X, y in [("Training", X_train, y_train), ("Validation", X_val, y_val)]:
        predictions = model.predict(X)
        mse = mean_squared_error(y, predictions)
        print(f"\n{name} ({len(y):,} bookings)")
        print(f"MAE:  {mean_absolute_error(y, predictions):.2f}")
        print(f"MSE:  {mse:.2f}")
        print(f"RMSE: {mse ** 0.5:.2f}")
        print(f"R²:   {r2_score(y, predictions):.3f}")
        if name == "Validation":
            comparison = pd.DataFrame({
                "Actual ADR": y.to_numpy(),
                "Predicted ADR": predictions.round(2),
            })
            print()
            print(comparison.head(10).to_string(index=False))


if __name__ == "__main__":
    main()