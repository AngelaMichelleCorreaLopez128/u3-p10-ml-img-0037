# Paso 1: Importación de librerías
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.preprocessing import StandardScaler
print("Angela Correa NC = 0037")
# Paso 2: Creación y guardado del Dataset Clínico (Etiquetado vs. No Etiquetado)
os.makedirs("datos", exist_ok=True)

# Ejercicio No 14: Clasificación de rayos X pulmonares (Sano vs Neumonía)
datos_rayosx = {
    "Placa_ID": [f"RX-{i:03d}" for i in range(1, 13)],
    "Opacidad_Pulmonar_Pct": [12, 15, 68, 75, 14, 11, 16, 13, 70, 78, 65, 72],
    "Simetria_Hemisferios": [0.95, 0.93, 0.58, 0.52, 0.94, 0.96, 0.92, 0.95, 0.55, 0.50, 0.60, 0.54],
    "Etiqueta": [0, 0, 1, 1, -1, -1, -1, -1, -1, -1, -1, -1]  # 0=Sano, 1=Anomalía, -1=Sin etiquetar
}

df = pd.DataFrame(datos_rayosx)
df.to_csv("datos/rayos_x_pulmonares.csv", index=False)

print("---2. RESUMEN DE ETIQUETAS INICIALES ---")
print(df["Etiqueta"].value_counts().rename({-1: "Sin Etiquetar (-1)", 0: "Sano (0)", 1: "Neumonía / Anomalía (1)"}))
# Paso 3: Escalado de Características
X = df[["Opacidad_Pulmonar_Pct", "Simetria_Hemisferios"]]
y_semi = df["Etiqueta"]

scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)
# Paso 4: Configuración y Entrenamiento Semisupervisado
# 1. Definimos el algoritmo base
modelo_base = RandomForestClassifier(n_estimators=100, random_state=42)

# 2. Lo convertimos en semisupervisado (threshold=0.85 exige 85% de seguridad para auto-etiquetar)
modelo_semisupervisado = SelfTrainingClassifier(
    estimator=modelo_base,
    threshold=0.85,
    verbose=True
)

# 3. Entrenamos combinando las 4 placas etiquetadas y las 8 sin etiquetar
modelo_semisupervisado.fit(X_escalado, y_semi)

# 4. Obtenemos las etiquetas finales aprendidas para toda la tabla
df["Prediccion_Final"] = modelo_semisupervisado.predict(X_escalado)
df["Estado_Final"] = df["Prediccion_Final"].map({0: "Sano", 1: "NEUMONÍA DETECTADA"})

print("\n--- 4. RESULTADOS TRAS EL AUTO-ENTRENAMIENTO ---")
print(df["Estado_Final"].value_counts())

print("\nPlacas con Neumonía descubiertas automáticamente:")
print(df[(df["Etiqueta"] == -1) & (df["Prediccion_Final"] == 1)])
# Paso 5: Visualización de Resultados (Antes vs. Después)
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Gráfica 1: Lo que sabía el sistema médico al principio
sns.scatterplot(
    data=df,
    x="Opacidad_Pulmonar_Pct",
    y="Simetria_Hemisferios",
    hue="Etiqueta",
    palette={-1: "lightgray", 0: "dodgerblue", 1: "crimson"},
    s=120,
    ax=axes[0]
)
axes[0].set_title("1. Datos Iniciales (67% Placas Sin Etiquetar en Gris) 0037")
axes[0].set_xlabel("Opacidad Pulmonar (%)")
axes[0].set_ylabel("Simetría de Hemisferios (0.0 - 1.0)")

# Gráfica 2: Lo que descubrió el modelo semisupervisado
sns.scatterplot(
    data=df,
    x="Opacidad_Pulmonar_Pct",
    y="Simetria_Hemisferios",
    hue="Estado_Final",
    palette={"Sano": "dodgerblue", "NEUMONÍA DETECTADA": "crimson"},
    s=120,
    ax=axes[1]
)
axes[1].set_title("2. Resultado Semisupervisado (Diagnósticos Propagados) 0037")
axes[1].set_xlabel("Opacidad Pulmonar (%)")
axes[1].set_ylabel("Simetría de Hemisferios (0.0 - 1.0)")

plt.tight_layout()
plt.show()
print("Angela Correa NC = 0037")