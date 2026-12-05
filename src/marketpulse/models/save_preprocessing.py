
"""Save preprocessing artifacts required for LSTM inference."""

import json
from pathlib import Path

import joblib
import pandas as pd

from marketpulse.models.prepare_data import (
    FEATURE_COLUMNS,
    prepare_lstm_data,
)


def main():
    data_path = Path("data/MSFT_features.csv")
    artifacts_dir = Path("artifacts")

    if not data_path.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {data_path}"
        )

    artifacts_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(data_path)

    # Recreate the same training preprocessing.
    result = prepare_lstm_data(
        data,
        lookback=60,
        train_ratio=0.80,
    )

    feature_scaler = result[4]
    target_scaler = result[5]

    joblib.dump(
        feature_scaler,
        artifacts_dir / "lstm_feature_scaler.joblib",
    )

    joblib.dump(
        target_scaler,
        artifacts_dir / "lstm_target_scaler.joblib",
    )

    metadata = {
        "ticker": "MSFT",
        "lookback": 60,
        "train_ratio": 0.80,
        "feature_columns": FEATURE_COLUMNS,
        "target": "Next_Day_Return",
    }

    with open(
        artifacts_dir / "lstm_metadata.json",
        "w",
    ) as file:
        json.dump(metadata, file, indent=4)

    print("LSTM preprocessing artifacts saved successfully!")

    print("\nSaved files:")
    print("- artifacts/lstm_feature_scaler.joblib")
    print("- artifacts/lstm_target_scaler.joblib")
    print("- artifacts/lstm_metadata.json")

    print(f"\nNumber of features: {len(FEATURE_COLUMNS)}")
    print(f"Lookback window: {metadata['lookback']}")


if __name__ == "__main__":
    main()
