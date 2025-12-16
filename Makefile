# ==========================
# Makefile pour projet ML
# ==========================

# Variables
PYTHON = python
PIP = pip
VENV = venv
REQ_FILE = requirements.txt
MAIN = main.py
IMAGE_NAME=yacinearbaoui/yacine_arbaoui_4ds8_mlops
TAG=latest
CONTAINER_NAME=mlops_container

# --------------------------
# 1. Installation
# --------------------------
install: $(VENV)/bin/activate
	@echo "Installation des dépendances..."
	$(PIP) install -r $(REQ_FILE)

# Crée l'environnement virtuel si nécessaire
$(VENV)/bin/activate:
	@echo "Création de l'environnement virtuel..."
	python3 -m venv $(VENV)
	@echo "Activation de l'environnement virtuel et installation des dépendances..."
	$(PIP) install -r $(REQ_FILE)

# --------------------------
# 2. Exécution du pipeline
# --------------------------
train:
	@echo "=== Lancement du pipeline d'entraînement ==="
	$(PYTHON) $(MAIN) --train

predict:
	@echo "=== Lancement des prédictions ==="
	$(PYTHON) $(MAIN) --predict

all: install train predict
	@echo "=== Pipeline complet exécuté ==="

# --------------------------
# 3. Etapes CI / qualité
# --------------------------
lint:
	@echo "=== Vérification de la qualité du code avec flake8 ==="
	flake8 *.py

format:
	@echo "=== Formatage du code avec black ==="
	black *.py

typecheck:
	@echo "=== Vérification des types avec mypy ==="
	mypy *.py

# --------------------------
# 4. Nettoyage
# --------------------------
clean:
	@echo "=== Nettoyage des fichiers temporaires ==="
	rm -f *.pyc
	rm -rf _pycache_
	rm -f *.pkl
	rm -f *.csv

.PHONY: install train predict all lint format typecheck clean
security:
	bandit -r . -ll
deploy:
	$(PYTHON) -m uvicorn app:app --reload --host 0.0.0.0 --port 8000

mlflow-ui:
	@echo "Démarrage de MLflow UI sur 0.0.0.0:5000 ..."
	mlflow ui --host 0.0.0.0 --port 5000 &

mlflow-server:
	@echo "Démarrage du serveur MLflow sur 0.0.0.0:5001 ..."
	mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns --host 0.0.0.0 --port 5001 &

# --------------------------
# 5. docker
# --------------------------
# Build de l’image Docker
build:
	docker build -t $(IMAGE_NAME):$(TAG) .

# Push de l’image vers Docker Hub
push:
	docker push $(IMAGE_NAME):$(TAG)

# Lancer le conteneur
run:
	docker run -d --name $(CONTAINER_NAME) -p 8000:8000 $(IMAGE_NAME):$(TAG)

# Arrêter et supprimer le conteneur
stop:
	docker stop $(CONTAINER_NAME) || true
	docker rm $(CONTAINER_NAME) || true
