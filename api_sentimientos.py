# ======================================
# API de Clasificación de Sentimientos
# ======================================

from fastapi import FastAPI
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import re
import emoji
import mysql.connector
from collections import Counter
from typing import Dict, Any
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from datetime import date, datetime

# -------------------------------
# 🔌 FUNCIÓN: conexión a MySQL
# -------------------------------
def get_db_connection():
    return mysql.connector.connect(
        host="localhost",
        user="root",
        password="",       
        database="Modelo"
    )

# -------------------------------
# 🧠 CARGAR MODELO BETO
# -------------------------------
print("Cargando modelo de sentimientos BERT (BETO)...")
model_name = "finiteautomata/beto-sentiment-analysis"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name)
model.eval()
torch.set_grad_enabled(False)

# -------------------------------
# 🧼 LIMPIEZA DE TEXTO
# -------------------------------
def limpiar_texto(texto: str) -> str:
    texto = str(texto)
    texto = emoji.replace_emoji(texto, replace="")
    texto = re.sub(r"http\S+", "", texto)
    texto = re.sub(r"@\w+", "", texto)
    texto = re.sub(r"[^A-Za-zÁÉÍÓÚáéíóúñÑ0-9\s!?¿.,]", " ", texto)
    texto = re.sub(r"\s+", " ", texto).strip()
    return texto

# -------------------------------
# 🔍 CLASIFICACIÓN
# -------------------------------
def clasificar_sentimiento(texto: str) -> Dict[str, Any]:
    texto_limpio = limpiar_texto(texto)

    inputs = tokenizer(
        texto_limpio,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=128
    )

    outputs = model(**inputs)
    probs = torch.softmax(outputs.logits, dim=1)[0]
    probs_np = probs.detach().cpu().numpy()

    etiquetas = ["negativo", "neutral", "positivo"]
    idx_max = int(probs_np.argmax())
    sentimiento = etiquetas[idx_max]

    return {
        "texto_original": texto,
        "texto_limpio": texto_limpio,
        "sentimiento": sentimiento,
        "probabilidades": {
            "negativo": float(probs_np[0]),
            "neutral": float(probs_np[1]),
            "positivo": float(probs_np[2])
        }
    }

# -------------------------------
# 🚀 FASTAPI
# -------------------------------
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class ComentarioInput(BaseModel):
    texto: str
    mecanico_id: int

# ==================================
# 1. GUARDAR COMENTARIO + MODELO
# ==================================
@app.post("/sentimiento")
def endpoint_sentimiento(data: ComentarioInput):
    resultado = clasificar_sentimiento(data.texto)

    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        sql = """
            INSERT INTO comentarios (mecanico_id, texto, sentimiento, puntuacion_sentimiento, toxicidad)
            VALUES (%s, %s, %s, %s, %s)
        """
        values = (
            data.mecanico_id,
            data.texto,
            resultado["sentimiento"],
            resultado["probabilidades"][resultado["sentimiento"]],
            0.00
        )
        cursor.execute(sql, values)
        conn.commit()
    finally:
        cursor.close()
        conn.close()

    return {"status": "ok", "resultado": resultado}

# ====================================
# 2. ESTADÍSTICAS DE TODOS (ranking)
# ====================================
@app.get("/estadisticas")
def obtener_estadisticas():
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        sql = """
            SELECT m.nombre,
                   COUNT(c.id) AS total_comentarios,
                   SUM(CASE WHEN c.sentimiento = 'positivo' THEN 1 ELSE 0 END) AS positivos,
                   SUM(CASE WHEN c.sentimiento = 'neutral' THEN 1 ELSE 0 END) AS neutrales,
                   SUM(CASE WHEN c.sentimiento = 'negativo' THEN 1 ELSE 0 END) AS negativos,
                   AVG(c.puntuacion_sentimiento) AS promedio_sentimiento
            FROM comentarios c
            JOIN mecanicos m ON c.mecanico_id = m.id
            GROUP BY m.id
            ORDER BY promedio_sentimiento DESC;
        """
        cursor.execute(sql)
        resultados = cursor.fetchall()
        columnas = [desc[0] for desc in cursor.description]
        data = [dict(zip(columnas, row)) for row in resultados]
    finally:
        cursor.close()
        conn.close()

    return {"mecanicos": data}

# ===========================================
# 3. ESTADÍSTICAS SOLO DE UN MECÁNICO
# ===========================================
@app.get("/estadisticas/{mecanico_id}")
def estadisticas_mecanico(mecanico_id: int):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        sql = """
            SELECT sentimiento, COUNT(*) 
            FROM comentarios
            WHERE mecanico_id = %s
            GROUP BY sentimiento
        """
        cursor.execute(sql, (mecanico_id,))
        datos = cursor.fetchall()
        if not datos:
            return {"mensaje": "Este mecánico aún no tiene comentarios"}
        estadisticas = {sent: int(count) for sent, count in datos}
    finally:
        cursor.close()
        conn.close()

    return {"mecanico_id": mecanico_id, "estadisticas": estadisticas}

# =======================================
# 4. DATASET PARA ENTRENAR MACHINE LEARNING
# =======================================
@app.get("/dataset-ml")
def generar_dataset_ml():
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        sql = """
            SELECT 
                m.id AS mecanico_id,
                COUNT(c.id) AS total_comentarios,
                SUM(CASE WHEN c.sentimiento = 'positivo' THEN 1 ELSE 0 END) AS positivos,
                SUM(CASE WHEN c.sentimiento = 'neutral' THEN 1 ELSE 0 END) AS neutrales,
                SUM(CASE WHEN c.sentimiento = 'negativo' THEN 1 ELSE 0 END) AS negativos,
                AVG(c.puntuacion_sentimiento) AS promedio_sentimiento
            FROM comentarios c
            JOIN mecanicos m ON c.mecanico_id = m.id
            GROUP BY m.id;
        """
        cursor.execute(sql)
        datos = cursor.fetchall()
        columnas = [desc[0] for desc in cursor.description]
        data = [dict(zip(columnas, fila)) for fila in datos]
    finally:
        cursor.close()
        conn.close()

    return {"dataset_para_machine_learning": data}

# =======================================
# 5. ESTADÍSTICAS DETALLADAS PARA DASHBOARD
# =======================================
@app.get("/estadisticas/detalladas/{mecanico_id}")
def estadisticas_detalladas(mecanico_id: int):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        sql_main = """
            SELECT 
                COUNT(*) AS total,
                AVG(puntuacion_sentimiento) AS promedio,
                SUM(CASE WHEN sentimiento='positivo' THEN 1 ELSE 0 END) AS positivos,
                SUM(CASE WHEN sentimiento='neutral' THEN 1 ELSE 0 END) AS neutrales,
                SUM(CASE WHEN sentimiento='negativo' THEN 1 ELSE 0 END) AS negativos
            FROM comentarios
            WHERE mecanico_id = %s
        """
        cursor.execute(sql_main, (mecanico_id,))
        main_data = cursor.fetchone()
        if not main_data or main_data[0] == 0:
            return {"mecanico_id": mecanico_id, "total_comentarios": 0}
        total, promedio, positivos, neutrales, negativos = main_data

        cursor.execute("""
            SELECT texto, sentimiento, puntuacion_sentimiento 
            FROM comentarios
            WHERE mecanico_id = %s
            ORDER BY id DESC LIMIT 5
        """, (mecanico_id,))
        recientes_rows = cursor.fetchall()
        recientes = [
            {"texto": r[0], "sentimiento": r[1], "puntuacion": float(r[2]) if r[2] else 0.0}
            for r in recientes_rows
        ]

        cursor.execute("SELECT texto FROM comentarios WHERE mecanico_id = %s", (mecanico_id,))
        textos = [row[0] for row in cursor.fetchall() if row[0]]
        palabras_raw = " ".join(textos).lower()
        palabras_raw = re.sub(r"[^a-záéíóúñ0-9\s]", " ", palabras_raw)
        palabras = palabras_raw.split()
        STOPWORDS = {"el", "la", "los", "las", "de", "y", "con", "por", "para", "que", "muy", "una", "este"}
        palabras_filtradas = [p for p in palabras if p not in STOPWORDS and len(p) > 3]
        palabras_mas_frecuentes = [{"palabra": w, "count": c} for w, c in Counter(palabras_filtradas).most_common(5)]
    finally:
        cursor.close()
        conn.close()

    return {
        "mecanico_id": mecanico_id,
        "total_comentarios": int(total),
        "promedio_sentimiento": float(promedio) if promedio else 0.0,
        "positivos": int(positivos),
        "neutrales": int(neutrales),
        "negativos": int(negativos),
        "comentarios_recientes": recientes,
        "palabras_mas_frecuentes": palabras_mas_frecuentes
    }

# =======================================
# 6. CLUSTERING CON HISTORIAL
# =======================================
@app.get("/clustering")
def clustering_mecanicos():
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            SELECT 
                m.id AS mecanico_id,
                m.nombre,
                COUNT(c.id) AS total,
                SUM(CASE WHEN c.sentimiento = 'positivo' THEN 1 ELSE 0 END) AS pos,
                SUM(CASE WHEN c.sentimiento = 'neutral' THEN 1 ELSE 0 END) AS neu,
                SUM(CASE WHEN c.sentimiento = 'negativo' THEN 1 ELSE 0 END) AS neg,
                AVG(c.puntuacion_sentimiento) AS prom
            FROM mecanicos m
            LEFT JOIN comentarios c ON m.id = c.mecanico_id
            GROUP BY m.id
        """)
        rows = cursor.fetchall()
    finally:
        cursor.close()
        conn.close()

    if not rows:
        return {"mensaje": "No hay datos para clustering"}

    datos_np = np.array([[r[2], r[3], r[4], r[5], r[6] if r[6] else 0] for r in rows])
    scaler = StandardScaler()
    datos_np_scaled = scaler.fit_transform(datos_np)

    k = 3
    modelo = KMeans(n_clusters=k, random_state=42)
    clusters = modelo.fit_predict(datos_np_scaled)

    mec = []
    for idx, r in enumerate(rows):
        mec.append({
            "mecanico_id": r[0],
            "nombre": r[1],
            "total": int(r[2]),
            "positivos": int(r[3]),
            "neutrales": int(r[4]),
            "negativos": int(r[5]),
            "promedio": float(r[6] if r[6] else 0),
            "cluster": int(clusters[idx])
        })

    cluster_promedios = {i: np.mean([mec[j]["promedio"] for j in range(len(mec)) if mec[j]["cluster"] == i]) for i in range(k)}
    clusters_ordenados = sorted(cluster_promedios, key=lambda x: cluster_promedios[x], reverse=True)
    etiquetas = ["⚙️ Calidad Alta", "🟧 Calidad Media", "🔴 Calidad Baja"]
    cluster_map = {clusters_ordenados[i]: etiquetas[i] for i in range(k)}

    hoy = date.today()
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        for m in mec:
            m["calidad"] = cluster_map[m["cluster"]]
            cursor.execute("""
                INSERT INTO historial_clusters (mecanico_id, fecha, promedio_sentimiento, cluster)
                VALUES (%s, %s, %s, %s)
            """, (m["mecanico_id"], hoy, m["promedio"], m["cluster"]))
        conn.commit()
    finally:
        cursor.close()
        conn.close()

    return {
        "clusters": mec,
        "descripcion_clusters": {
            "⚙️ Calidad Alta": "Mecánicos con mejor promedio de satisfacción",
            "🟧 Calidad Media": "Mecánicos con promedio intermedio",
            "🔴 Calidad Baja": "Mecánicos con menor promedio de satisfacción"
        }
    }

# =======================================
# 7. EVOLUCIÓN DE UN MECÁNICO
# =======================================
@app.get("/evolucion/{mecanico_id}")
def evolucion_mecanico(mecanico_id: int):
    conn = get_db_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            SELECT fecha, promedio_sentimiento, cluster
            FROM historial_clusters
            WHERE mecanico_id = %s
            ORDER BY fecha ASC
        """, (mecanico_id,))
        rows = cursor.fetchall()

        if not rows:
            return {"mensaje": "No hay historial para este mecánico"}

        historial = [
            {"fecha": r[0].strftime("%Y-%m-%d"), "promedio_sentimiento": float(r[1]), "cluster": int(r[2])}
            for r in rows
        ]
    finally:
        cursor.close()
        conn.close()

    return {"mecanico_id": mecanico_id, "historial": historial}

# ============================
# ▶ EJECUCIÓN LOCAL
# ============================
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api_sentimientos:app", host="127.0.0.1", port=8002, reload=True)
