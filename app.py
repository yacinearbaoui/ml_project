from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
from sklearn.ensemble import GradientBoostingClassifier

from model_pipeline import preprocess_data, load_model, predict

app = FastAPI()

# Load model at startup
model = load_model("gradient_boosting_loan_model.pkl")
trained_columns = model.feature_names_in_

# --------------------------- MODELS ---------------------------

class LoanData(BaseModel):
    Loan_ID: str
    Gender: str
    Married: str
    Dependents: str
    Education: str
    Self_Employed: str
    ApplicantIncome: float
    CoapplicantIncome: float
    LoanAmount: float
    Loan_Amount_Term: float | None = None
    Credit_History: float
    Property_Area: str

class RetrainParams(BaseModel):
    learning_rate: float = 0.1
    n_estimators: int = 100
    max_depth: int = 3


# --------------------------- PREDICT ---------------------------

@app.post("/predict")
def predict_loan(data: LoanData):
    try:
        df = pd.DataFrame([data.dict()])

        # Remove Loan_ID before preprocessing
        if "Loan_ID" in df.columns:
            df = df.drop("Loan_ID", axis=1)

        df_processed = preprocess_data(df, is_train=False)

        # Add missing columns
        for col in trained_columns:
            if col not in df_processed.columns:
                df_processed[col] = 0

        df_processed = df_processed[trained_columns]

        pred = predict(model, df_processed)[0]
        result = "Approved" if pred == 1 else "Rejected"

        return {"Loan_ID": data.Loan_ID, "prediction": result}

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


# --------------------------- RETRAIN ---------------------------

@app.post("/retrain")
def retrain_model(params: RetrainParams):
    global model, trained_columns

    try:
        # Load training dataset
        df = pd.read_csv("data/train.csv")

        # Separate label
        y = df["Loan_Status"].map({"Y": 1, "N": 0})
        X = df.drop(["Loan_Status"], axis=1)

        # Remove Loan_ID
        if "Loan_ID" in X.columns:
            X = X.drop("Loan_ID", axis=1)

        # Preprocess training data
        X_processed = preprocess_data(X, is_train=True)

        # Create new model with new hyperparameters
        new_model = GradientBoostingClassifier(
            learning_rate=params.learning_rate,
            n_estimators=params.n_estimators,
            max_depth=params.max_depth
        )

        # Train model
        new_model.fit(X_processed, y)

        # Save new model
        joblib.dump(new_model, "gradient_boosting_loan_model.pkl")

        # Reload model in memory
        model = new_model
        trained_columns = new_model.feature_names_in_

        return {
            "message": "Model retrained successfully",
            "hyperparameters_used": params.dict()
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
