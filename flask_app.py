from flask import Flask, render_template, request, jsonify
import pandas as pd
import joblib
from model_pipeline import preprocess_data, predict
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import numpy as np

app = Flask(__name__)

# Load initial model
model = joblib.load("gradient_boosting_loan_model.pkl")
trained_columns = model.feature_names_in_

# -----------------------------------------------------
# HOME + PREDICT
# -----------------------------------------------------

@app.route("/", methods=["GET", "POST"])
def index():
    global model, trained_columns

    if request.method == "POST":
        form_data = request.form.to_dict()
        df = pd.DataFrame([form_data])

        # Convert numeric fields
        numeric_cols = [
            "ApplicantIncome", "CoapplicantIncome",
            "LoanAmount", "Loan_Amount_Term", "Credit_History"
        ]
        for col in numeric_cols:
            if col in df.columns and df[col].iloc[0] != "":
                df[col] = pd.to_numeric(df[col])

        # Remove Loan_ID if exists
        df = df.drop(columns=["Loan_ID"], errors="ignore")

        # Preprocess
        df_processed = preprocess_data(df, is_train=False)

        # Align with training columns
        for col in trained_columns:
            if col not in df_processed.columns:
                df_processed[col] = 0
        df_processed = df_processed[trained_columns]

        # Predict
        pred = predict(model, df_processed)[0]
        result = "Approved" if pred == 1 else "Rejected"

        return render_template("result.html", result=result)

    return render_template("index.html")

# -----------------------------------------------------
# RETRAIN (JSON POST)
# -----------------------------------------------------

@app.route("/retrain", methods=["GET", "POST"])
def retrain():
    global model, trained_columns

    # Handle GET request - render the retrain page
    if request.method == "GET":
        return render_template("retrain.html")

    # Handle POST request - retrain the model
    try:
        data = request.get_json()
        learning_rate = float(data.get("learning_rate", 0.1))
        n_estimators = int(data.get("n_estimators", 100))
        max_depth = int(data.get("max_depth", 3))

        # Load training dataset
        df = pd.read_csv("data/train.csv")
        y = df["Loan_Status"].map({"Y": 1, "N": 0})
        X = df.drop(["Loan_Status", "Loan_ID"], axis=1, errors="ignore")

        # Preprocess training data
        X_processed = preprocess_data(X, is_train=True)

        # Evaluate old model on training data
        old_predictions = model.predict(X_processed)
        old_accuracy = accuracy_score(y, old_predictions)
        old_confusion = confusion_matrix(y, old_predictions)

        # Get old model hyperparameters
        old_hyperparameters = {
            "learning_rate": model.learning_rate,
            "n_estimators": model.n_estimators,
            "max_depth": model.max_depth
        }

        # Train new model
        new_model = GradientBoostingClassifier(
            learning_rate=learning_rate,
            n_estimators=n_estimators,
            max_depth=max_depth,
            random_state=42
        )
        new_model.fit(X_processed, y)

        # Evaluate new model on training data
        new_predictions = new_model.predict(X_processed)
        new_accuracy = accuracy_score(y, new_predictions)
        new_confusion = confusion_matrix(y, new_predictions)

        # Determine which model is better
        better_model = "new" if new_accuracy > old_accuracy else "old"
        
        # Save the better model
        if better_model == "new":
            joblib.dump(new_model, "gradient_boosting_loan_model.pkl")
            # Also save old model as backup
            joblib.dump(model, "gradient_boosting_loan_model_backup.pkl")
            model = new_model
            trained_columns = new_model.feature_names_in_
            model_status = "New model saved! The improved model is now active."
        else:
            # Save new model as backup
            joblib.dump(new_model, "gradient_boosting_loan_model_backup.pkl")
            model_status = "Old model retained. New model saved as backup."

        # Format confusion matrices for display
        old_confusion_str = np.array2string(old_confusion, separator=', ')
        new_confusion_str = np.array2string(new_confusion, separator=', ')

        return jsonify({
            "message": "Model comparison completed",
            "status": model_status,
            "comparison": {
                "better_model": better_model,
                "old_model": {
                    "accuracy": float(old_accuracy),
                    "confusion_matrix": old_confusion_str,
                    "hyperparameters": old_hyperparameters
                },
                "new_model": {
                    "accuracy": float(new_accuracy),
                    "confusion_matrix": new_confusion_str,
                    "hyperparameters": {
                        "learning_rate": learning_rate,
                        "n_estimators": n_estimators,
                        "max_depth": max_depth
                    }
                }
            }
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)