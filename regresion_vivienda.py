"""Regresión Lineal - Predicción del precio de una vivienda
Materia: Inteligencia Artificial
Integrantes: Abigail Pineda Hernández, Ileana Sarait Cruz Perez
Grado y grupo: 6°B """

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 1. Datos: metros cuadrados (X) y precio de venta en miles de USD (Y)

metros = np.array([50, 60, 65, 70, 85, 90, 100, 110, 120, 130]).reshape(-1, 1)
precio = np.array([80, 95, 100, 110, 130, 140, 155, 170, 185, 200])

# 2. División en entrenamiento (80%) y prueba (20%)
X_train, X_test, y_train, y_test = train_test_split(
    metros, precio, test_size=0.2, random_state=42
)

# 3. Creación y entrenamiento del modelo
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 4. Predicciones sobre el conjunto de prueba
y_pred = modelo.predict(X_test)

# 5. Evaluación del modelo
print(f"Pendiente: {modelo.coef_[0]:.2f}")
print(f"Intercepto: {modelo.intercept_:.2f}")
print(f"R2: {r2_score(y_test, y_pred):.3f}")
print(f"ECM: {mean_squared_error(y_test, y_pred):.2f}")

# 6. Predicción para una vivienda nueva
nueva_casa = np.array([[95]])
prediccion = modelo.predict(nueva_casa)
print(f"Precio estimado (95 m2): {prediccion[0]:.2f} mil USD")
