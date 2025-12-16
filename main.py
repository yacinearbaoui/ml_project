import warnings
import mlflow

warnings.filterwarnings("ignore")

# Importer la fonction retrain avec MLflow
from model_pipeline import retrain, create_submission

def main():
    """Pipeline complet pour la prédiction de prêts avec MLflow."""

    # Chemins des fichiers de données
    train_path = "data/train.csv"
    test_path = "data/test.csv"
    model_path = "gradient_boosting_loan_model.pkl"

    print("=== Pipeline de Prédiction de Prêts - Modèle Gradient Boosting + MLflow ===\n")

    # Étape 1: Entraînement et logging avec MLflow
    print("1. Entraînement du modèle avec MLflow...")
    results = retrain(
        train_path,
        test_path,
        out_path=model_path,
        n_estimators=200,
        learning_rate=0.1,
        max_depth=3
    )
    print(f"Accuracy obtenue: {results['metrics']['accuracy']:.4f}\n")

    # Étape 2: Prédictions finales
    print("2. Création des prédictions sur les données de test finales...")
    final_predictions = results['metrics']['predictions']
    # Si vous voulez créer un CSV de soumission
    # Remplacer data["test_ids"] par None si vous ne l'avez pas
    # create_submission(final_predictions, test_ids, "submission.csv")

    print(f"Nombre de prédictions: {len(final_predictions)}")
    print(f"Prêts approuvés: {sum(final_predictions == 1)}")
    print(f"Prêts refusés: {sum(final_predictions == 0)}\n")

    print("=== Pipeline terminé avec succès ===")
    print("Ouvrir MLflow UI pour visualiser les runs:")
    print("Command: mlflow ui -> http://127.0.0.1:5000")

if __name__ == "__main__":
    main()
