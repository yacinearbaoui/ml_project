import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import GradientBoostingClassifier
import warnings
import pickle
import mlflow
import mlflow.sklearn

warnings.filterwarnings("ignore")

# ----------------------------
# MLflow Tracking Server
# ----------------------------
mlflow.set_tracking_uri("http://127.0.0.1:5001")  # Change if your server is on another host
mlflow.set_experiment("Loan_Prediction_Experiment")

# ----------------------------
# Préprocessing
# ----------------------------
target_encoder = {"Y": 1, "N": 0}
preprocessing_params = {}

# ----------------------------
# Fonctions de preprocessing
# ----------------------------
def encode_categorical_features(df, is_train=True):
    df_encoded = df.copy()
    if "Gender" in df_encoded.columns:
        mode_val = df_encoded["Gender"].mode()[0] if is_train else "Male"
        df_encoded["Gender"] = df_encoded["Gender"].fillna(mode_val)
        df_encoded["Male"] = (df_encoded["Gender"] == "Male").astype(int)
        df_encoded.drop("Gender", axis=1, inplace=True)
    if "Married" in df_encoded.columns:
        mode_val = df_encoded["Married"].mode()[0] if is_train else "Yes"
        df_encoded["Married"] = df_encoded["Married"].fillna(mode_val)
        df_encoded["Married_Yes"] = (df_encoded["Married"] == "Yes").astype(int)
        df_encoded.drop("Married", axis=1, inplace=True)
    if "Dependents" in df_encoded.columns:
        df_encoded["Dependents"] = df_encoded["Dependents"].fillna("0")
        rpl = {"0": 0, "1": 1, "2": 2, "3+": 3}
        df_encoded["Dependents"] = df_encoded["Dependents"].replace(rpl).astype(int)
    if "Education" in df_encoded.columns:
        df_encoded["Education_Graduate"] = (df_encoded["Education"] == "Graduate").astype(int)
        df_encoded.drop("Education", axis=1, inplace=True)
    if "Self_Employed" in df_encoded.columns:
        mode_val = df_encoded["Self_Employed"].mode()[0] if is_train else "No"
        df_encoded["Self_Employed"] = df_encoded["Self_Employed"].fillna(mode_val)
        df_encoded["Self_Employed_Yes"] = (df_encoded["Self_Employed"] == "Yes").astype(int)
        df_encoded.drop("Self_Employed", axis=1, inplace=True)
    if "Property_Area" in df_encoded.columns:
        property_area_dummies = pd.get_dummies(df_encoded["Property_Area"], prefix="Property_Area")
        df_encoded = pd.concat([df_encoded, property_area_dummies], axis=1)
        df_encoded.drop("Property_Area", axis=1, inplace=True)
    if "Credit_History" in df_encoded.columns:
        mode_val = df_encoded["Credit_History"].mode()[0] if is_train else 1.0
        df_encoded["Credit_History"] = df_encoded["Credit_History"].fillna(mode_val)
    if "LoanAmount" in df_encoded.columns:
        mean_val = df_encoded["LoanAmount"].mean()
        df_encoded["LoanAmount"] = df_encoded["LoanAmount"].fillna(mean_val)
    if "Loan_Amount_Term" in df_encoded.columns:
        df_encoded.drop("Loan_Amount_Term", axis=1, inplace=True)
    return df_encoded

def handle_missing_values(df, is_train=True):
    df_clean = df.copy()
    if is_train:
        preprocessing_params["mean_LoanAmount"] = df_clean["LoanAmount"].mean()
        preprocessing_params["mode_Credit_History"] = df_clean["Credit_History"].mode()[0]
    return df_clean

def preprocess_data(df, is_train=True):
    df_processed = encode_categorical_features(df, is_train)
    df_processed = handle_missing_values(df_processed, is_train)
    return df_processed

def prepare_data(train_path, test_path):
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    print(f"Train shape: {train.shape}, Test shape: {test.shape}")
    train_processed = preprocess_data(train, is_train=True)
    test_processed = preprocess_data(test, is_train=False)
    X = train_processed.drop(["Loan_ID", "Loan_Status"], axis=1, errors="ignore")
    y = train_processed["Loan_Status"].map(target_encoder)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    X_final_test = test_processed.drop(["Loan_ID"], axis=1, errors="ignore")
    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_final_test": X_final_test,
        "test_ids": test_processed["Loan_ID"] if "Loan_ID" in test_processed.columns else None,
    }

# ----------------------------
# Modèle
# ----------------------------
def train_model(X_train, y_train, random_state=42, **gb_kwargs):
    params = {"n_estimators": 100, "random_state": random_state}
    params.update(gb_kwargs or {})
    model = GradientBoostingClassifier(**params)
    model.fit(X_train, y_train)
    print("Modèle Gradient Boosting Classifier entraîné avec paramètres:", params)
    return model

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy du modèle: {accuracy:.4f}")
    return {"accuracy": accuracy, "predictions": y_pred, "actual": y_test}

def save_model(model, file_path):
    with open(file_path, "wb") as f:
        pickle.dump({
            "model": model,
            "preprocessing_params": preprocessing_params,
            "target_encoder": target_encoder,
        }, f)
    print(f"Modèle sauvegardé dans: {file_path}")

def load_model(file_path):
    with open(file_path, "rb") as f:
        saved_data = pickle.load(f)
    global preprocessing_params, target_encoder
    preprocessing_params = saved_data["preprocessing_params"]
    target_encoder = saved_data["target_encoder"]
    print(f"Modèle chargé depuis: {file_path}")
    return saved_data["model"]

def create_submission(predictions, test_ids, file_name="submission.csv"):
    submission = pd.DataFrame({
        "Loan_ID": test_ids,
        "Loan_Status": ["Y" if p == 1 else "N" for p in predictions],
    })
    submission.to_csv(file_name, index=False)
    print(f"Fichier de soumission créé : {file_name}")
    return submission

# ----------------------------
# Fonction de retrain avec MLflow
# ----------------------------
def retrain(train_path,
            test_path,
            out_path="gradient_boosting_loan_model.pkl",
            random_state=42,
            **gb_kwargs):
    """
    Prépare les données, entraîne le modèle, logge sur MLflow et sauvegarde le modèle.
    """
    with mlflow.start_run():

        # Logger hyperparamètres
        mlflow.log_params({"random_state": random_state, **gb_kwargs})

        data = prepare_data(train_path, test_path)
        X_train = data["X_train"]
        y_train = data["y_train"]
        X_val = data["X_test"]
        y_val = data["y_test"]

        model = train_model(X_train, y_train, random_state=random_state, **gb_kwargs)
        eval_res = evaluate_model(model, X_val, y_val)
        mlflow.log_metric("accuracy", eval_res["accuracy"])

        save_model(model, out_path)
        mlflow.sklearn.log_model(model, "gradient_boosting_model")
        mlflow.log_text("\n".join(list(X_train.columns)), "feature_names.txt")

        print(f"Run MLflow terminé. Accuracy: {eval_res['accuracy']:.4f}")

        return {
            "metrics": eval_res,
            "model_path": out_path,
            "feature_names": list(X_train.columns),
        }
