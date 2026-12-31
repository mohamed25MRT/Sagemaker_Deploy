import argparse
import json
import os
import pandas as pd
import joblib
import tarfile
#from sklearn.ensemble import LogisticRegression
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
#from sagemaker.sklearn.model import SKLearnModel

# Sagemaker Training Entry Point
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--C", type=float, default=1.0)
    parser.add_argument("--max-iter", type=int, default=1000)
    parser.add_argument("--target-col", type=str, default="Ownership")
    parser.add_argument("--text-col", type=str, default="Short_Desc")    
    parser.add_argument("--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR", "./local_model"))
    parser.add_argument("--train", type=str, default=os.environ.get("SM_CHANNEL_TRAIN", "./local_data"))
    parser.add_argument("--output-dir", type=str, default="./local_model")
    args = parser.parse_args()

    # Ensure local output folders exist
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)

    # 1. Load CSV from the SageMaker training channel directory
    csv_files = [f for f in os.listdir(args.train) if f.endswith(".csv")]
    if not csv_files:
        raise FileNotFoundError(f"No CSV file found in directory: {args.train}")

    csv_path = os.path.join(args.train, csv_files[0])
    df = pd.read_csv(csv_path)
    print(f"Loaded {csv_path} | Total rows: {len(df)}")

    # 2. Separate labeled rows (45 with Ownership) vs blank test rows (15 blank)
    train_df = df[df[args.target_col].notna() & (df[args.target_col].astype(str).str.strip() != "")]
    test_df = df[df[args.target_col].isna() | (df[args.target_col].astype(str).str.strip() == "")]
    print(f"Labeled training rows: {len(train_df)} | Blank test rows: {len(test_df)}")

    
   # 3. Prepare numeric features (one-hot encode any non-numeric feature columns if needed)
    X_all = train_df [args.text_col].fillna("")
    y_all = train_df[args.target_col]
    print("X shape:", X_all.shape, "| y shape:", y_all.shape)

    # Internal split of the 45 labeled rows to measure validation performance
    X_train, X_val, y_train, y_val = train_test_split(
        X_all, y_all, test_size=0.2, random_state=42, stratify=y_all
    )
    print("X Train shape:", X_train.shape, "| y Train shape:", y_train.shape)

    # 4. Build and train TF-IDF + Logistic Regression pipeline
    model = Pipeline([
        ("tfidf", TfidfVectorizer(stop_words="english", ngram_range=(1, 2))),
        ("clf", LogisticRegression(C=args.C, max_iter=args.max_iter, random_state=42)),
    ])
    model.fit(X_train, y_train)

   # 5. Evaluate on the held-out validation slice
    val_preds = model.predict(X_val)
    acc = accuracy_score(y_val, val_preds)
    f1_weighted = f1_score(y_val, val_preds, average="weighted", zero_division=0)
    print(f"\nValidation Accuracy: {acc:.4f}")
    print(f"Validation Weighted F1: {f1_weighted:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_val, val_preds, zero_division=0))

    # Save evaluation.json (for your local quality gate / SageMaker Pipeline)
    eval_report = {
        "metrics": {
            "accuracy": {"value": round(float(acc), 4)},
            "f1_weighted": {"value": round(float(f1_weighted), 4)},
        }
    }
    eval_path = os.path.join(args.output_dir, "evaluation.json")
    with open(eval_path, "w") as f:
        json.dump(eval_report, f, indent=2)
    print(f"Saved evaluation report to {eval_path}")

    # Refit on ALL 45 labeled rows before saving for final deployment
    model.fit(X_all, y_all)

    # Save model + text column names (so inference always aligns columns)
    artifact = {
        "model": model,
        "text_col": args.text_col,
    }
    model_path = os.path.join(args.model_dir, "model.joblib")
    joblib.dump(artifact, model_path)
    print(f"Saved model artifact to {model_path}")

    with tarfile.open("model.tar.gz", "w:gz") as tar:
        tar.add("local_model/model.joblib", arcname="model.joblib")
        tar.add("local_model/evaluation.json", arcname="evaluation.json")
    print("Created model.tar.gz successfully!")

    # ========================================================#
    # 6. Predict on the 15 blank Ownership rows
    if len(test_df) > 0:
        X_test = test_df[args.text_col].fillna("").astype(str)
        test_preds = model.predict(X_test)
        test_df["Predicted_Ownership"] = test_preds

        print("\nPredictions for the blank Ownership rows:")
        print(test_df[[args.text_col, "Predicted_Ownership"]].to_string(index=False))

        preds_path = os.path.join(args.output_dir, "test_predictions.csv")
        test_df.to_csv(preds_path, index=False)
        print(f"\nSaved predictions to {preds_path}")

    # ---------------------------------------------------------
# SageMaker Inference Hooks (for Endpoint Deployment)
# ---------------------------------------------------------
def model_fn(model_dir):
    return joblib.load(os.path.join(model_dir, "model.joblib"))


def input_fn(request_body, request_content_type):
    if request_content_type == "application/json":
        data = json.loads(request_body)
        return pd.DataFrame(data if isinstance(data, list) else [data])
    raise ValueError(f"Unsupported content type: {request_content_type}")


def predict_fn(input_data, artifact):
    model = artifact["model"]
    text_col = artifact["text_col"]
    X = input_data[text_col].fillna("").astype(str)
    preds = model.predict(X).tolist()
    probs = model.predict_proba(X).tolist() if hasattr(model, "predict_proba") else None
    return {"predictions": preds, "probabilities": probs}


def output_fn(prediction, response_content_type):
    if response_content_type == "application/json":
        return json.dumps(prediction)
    raise ValueError(f"Unsupported content type: {response_content_type}")

