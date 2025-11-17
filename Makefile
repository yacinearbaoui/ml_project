# ==========================
# Makefile pour projet ML
# ==========================

# Variables
PYTHON = python
PIP = pip
VENV = venv
REQ_FILE = requirements.txt
MAIN = main.py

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