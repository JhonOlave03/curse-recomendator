import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.metrics import AUC

# Leer archivo Excel
df = pd.read_excel("Datos_usuarios.xlsx")

# Mostrar los primeros registros
#print(df.head())

# Copiar el DataFrame
df_encoded = df.copy()

# Codificar columnas categóricas
label_encoders = {}
for column in df_encoded.columns:
    if df_encoded[column].dtype == object:
        le = LabelEncoder()
        df_encoded[column] = le.fit_transform(df_encoded[column].astype(str))
        label_encoders[column] = le

# Cursos objetivo que la red va a predecir (multi-label)
courses = ["Canto", "CPA", "RCP", "Altura", "Trabajo con menores",
           "enfermedades primarias", "Trading", "Resucitar"]

X = df_encoded.drop(columns=courses)
Y = df_encoded[courses]


# Separar datos de entrenamiento y prueba
X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42)

# Crear red neuronal
model = Sequential()
model.add(Dense(64, activation='relu', input_shape=(X.shape[1],)))
model.add(Dense(32, activation='relu'))
model.add(Dense(Y.shape[1], activation='sigmoid'))  # Sigmoid para multi-etiqueta

# Compilar modelo
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=[AUC(name="auc")])

# Entrenar
history = model.fit(X_train, Y_train, epochs=30, batch_size=8, validation_split=0.1)

loss, auc = model.evaluate(X_test, Y_test)
print(f"Test Loss: {loss}, Test AUC: {auc}")

predictions = model.predict(X_test)
# Convertir predicciones en etiquetas (umbral 0.5)
predicted_labels = (predictions > 0.5).astype(int)

# Mostrar algunos resultados
for i in range(5):
    print(f"Entrada: {X_test.iloc[i].to_dict()}")
    print(f"Predicción: {predicted_labels[i]}")
    print(f"Realidad: {Y_test.iloc[i].to_dict()}\n")

