
import argparse, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

def main():
    parser = argparse.ArgumentParser(description="Batch customer churn scoring")
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--metadata", required=True)
    args = parser.parse_args()

    model = joblib.load(args.model)
    metadata = json.loads(Path(args.metadata).read_text())
    expected = metadata["features"]
    threshold = float(metadata["threshold"])

    raw = pd.read_csv(args.input)
    record_ids = raw["customerID"].astype(str) if "customerID" in raw else pd.Series(
        [f"record_{i}" for i in range(len(raw))]
    )
    X_new = raw.drop(columns=["customerID", "Churn"], errors="ignore").copy()
    if "TotalCharges" in X_new:
        X_new["TotalCharges"] = pd.to_numeric(X_new["TotalCharges"], errors="coerce")

    for col in expected:
        if col not in X_new:
            X_new[col] = np.nan
    X_new = X_new[expected]

    probabilities = model.predict_proba(X_new)[:, 1]
    predictions = (probabilities >= threshold).astype(int)
    result = pd.DataFrame({
        "record_id": record_ids,
        "churn_probability": probabilities,
        "predicted_churn": np.where(predictions == 1, "Yes", "No"),
        "decision_threshold": threshold
    })
    result.to_csv(args.output, index=False)
    print(f"Scored {len(result)} records -> {args.output}")

if __name__ == "__main__":
    main()
