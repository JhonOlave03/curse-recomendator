import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import nltk
import unicodedata
import re
from fuzzywuzzy import process

def encontrar_nombre_mas_cercano(nombre_usuario):
    nombre_usuario_norm = normalizar_texto(nombre_usuario)
    nombres_norm = df['nombre_normalizado'].tolist()
    nombre_match, score = process.extractOne(nombre_usuario_norm, nombres_norm)

    if score >= 80:
        fila = df[df['nombre_normalizado'] == nombre_match].iloc[0]
        nombre_real = fila['Course Name']
        if score < 100:
            print(f"¿Te referías a: '{nombre_real}'?")
        return nombre_real
    else:
        return None


def normalizar_texto(texto):
    texto = str(texto).lower()
    texto = unicodedata.normalize('NFD', texto)
    texto = texto.encode('ascii', 'ignore').decode('utf-8')
    texto = re.sub(r'[^a-z0-9\s]', '', texto)
    return texto.strip()

# Descargar stopwords
nltk.download('stopwords')
from nltk.corpus import stopwords
stop_words_spanish = stopwords.words('spanish')

# Cargar archivo
df = pd.read_excel("cursos.xlsx")

df['nombre_normalizado'] = df['Course Name'].apply(normalizar_texto)
df = df.drop_duplicates(subset=['Course Name'], keep='first')
# Crear campo de texto combinado
df['texto_completo'] = (
    df['Course Name'].fillna('') + ' ' +
    df['Category(es)'].astype(str) + ' ' +
    df['Topics'].fillna('')
)

# Vectorización con stopwords en español
vectorizer = TfidfVectorizer(stop_words=stop_words_spanish)
tfidf_matrix = vectorizer.fit_transform(df['texto_completo'])

# Similaridad de coseno
cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
sim_df = pd.DataFrame(cosine_sim, index=df['Course Name'], columns=df['Course Name'])

# Función recomendadora
def recomendar_cursos(nombre_curso, n=5):
    if nombre_curso not in sim_df.columns:
        print(f"Curso '{nombre_curso}' no encontrado en columnas.")
        return []

    columna = sim_df[nombre_curso]

    # Asegurarse de que es una Serie, no un DataFrame
    if isinstance(columna, pd.Series):
        recomendaciones = columna.sort_values(ascending=False)[1:n+1]
        return recomendaciones
    else:
        print(f"'{nombre_curso}' se refiere a múltiples columnas (duplicados en Course Name).")
        return []


# # Pedir el nombre del curso al usuario
# nombre = input("Escribe el nombre del curso para obtener recomendaciones: ")

# # Llamar a la función con el nombre ingresado
# recomendaciones = recomendar_cursos(nombre)

# # Mostrar resultados
# print("\nCursos recomendados similares a '{}':".format(nombre))
# print(recomendaciones)

if __name__ == "__main__":
    nombre_usuario = input("Escribe el nombre del curso para obtener recomendaciones: ")
    nombre_real = encontrar_nombre_mas_cercano(nombre_usuario)

if nombre_real:
    print(f"Curso identificado como: {nombre_real}")

    if nombre_real in sim_df.columns:
        recomendaciones = recomendar_cursos(nombre_real)
        if not recomendaciones.empty:
            print(f"\nCursos recomendados similares a '{nombre_real}':\n")
            for curso in recomendaciones.index:
                fila = df[df['Course Name'] == curso].iloc[0]
                print(f"Nombre: {fila['Course Name']}")
                print(f"Categoría: {fila['Category(es)']}")
                print(f"Temas: {fila['Topics']}")
                print("-" * 50)
        else:
            print("No se encontraron recomendaciones.")
    else:
        print(f"'{nombre_real}' no está en las columnas del dataframe de similitud.")
else:
    print("No se encontró ningún curso parecido. Intenta escribir otro nombre.")

