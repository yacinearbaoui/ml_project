# 1. Utiliser une image Python officielle
FROM python:3.10-slim

# 2. Définir le répertoire de travail dans le conteneur
WORKDIR /app

# 3. Copier les fichiers du projet dans l'image Docker
COPY . /app

# 4. Installer les dépendances
RUN pip install --no-cache-dir -r requirements.txt

# 5. Exposer le port utilisé par FastAPI (généralement 8000)
EXPOSE 8000

# 6. Lancer le serveur FastAPI avec uvicorn
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
