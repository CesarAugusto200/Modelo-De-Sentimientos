# modelo_prediccion.py

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
import joblib

# ===============================
# Cargar dataset desde el endpoint
# ===============================
import requests
resp = requests.get("http://127.0.0.1:8002/dataset-ml").json()
data = pd.DataFrame(resp["dataset_para_machine_learning"])

# ===============================
# Variables
# ===============================
X = data[["total_comentarios", "positivos", "neutrales", "negativos"]]
y = data["promedio_sentimiento"]

# ===============================
# Entrenar modelo
# ===============================
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)
model = LinearRegression()
model.fit(X_train, y_train)

joblib.dump(model, "modelo_prediccion.pkl")
print("Modelo entrenado y guardado")
