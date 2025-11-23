import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import re
import emoji

# =====================================================
#  CARGA DEL MODELO DE SENTIMIENTOS (BETO)
# =====================================================
print("🔄 Cargando modelo de sentimientos BERT (BETO)...")
MODEL_NAME = "finiteautomata/beto-sentiment-analysis"

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)

# Se desactiva el modo de entrenamiento
model.eval()
torch.set_grad_enabled(False)
print("✅ Modelo cargado correctamente.\n")


# =====================================================
#  LIMPIEZA DE TEXTO
# =====================================================
def limpiar_texto(texto: str) -> str:
    """
    Limpieza avanzada para mejorar la precisión del modelo.
    NO modifica el significado del comentario.
    """

    texto = str(texto).lower()  # todo en minúsculas
    texto = emoji.replace_emoji(texto, replace='')  # remover emojis

    texto = re.sub(r"http\S+|www\S+", "", texto)  # links
    texto = re.sub(r"@\w+", "", texto)  # menciones
    texto = re.sub(r"\d+", "", texto)  # números
    texto = re.sub(r"[^A-Za-záéíóúñü\s!?¿.,]", " ", texto)  # solo español
    texto = re.sub(r"\s+", " ", texto).strip()  # espacios extra

    return texto


# =====================================================
#  FUNCIÓN DE CLASIFICACIÓN
# =====================================================
def clasificar_sentimiento(texto: str) -> dict:
    """
    Recibe un texto y devuelve predicción de sentimiento.
    """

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

    etiquetas = ["negativo", "neutral", "positivo"]
    idx_max = torch.argmax(probs).item()
    sentimiento = etiquetas[idx_max]

    return {
        "texto_original": texto,
        "texto_limpio": texto_limpio,
        "sentimiento": sentimiento,
        "probabilidades": {
            "negativo": float(probs[0]),
            "neutral": float(probs[1]),
            "positivo": float(probs[2])
        }
    }


# =====================================================
#  PRUEBA EN CONSOLA (TIEMPO REAL)
# =====================================================
if __name__ == "__main__":
    print("=== PRUEBA EN TIEMPO REAL ===")
    print("Escribe un comentario y te dire su sentimiento.")
    print("Escribe 'salir' para terminar.\n")

    while True:
        texto = input("👉 Tu comentario: ")

        if texto.lower() in ["salir", "exit", "quit"]:
            print("\n🧠 Modelo finalizado.")
            break

        try:
            resultado = clasificar_sentimiento(texto)

            # Colores en consola (más profesional)
            sentimiento = resultado['sentimiento']
            colores = {
                "positivo": "\033[92m",
                "neutral": "\033[94m",
                "negativo": "\033[91m"
            }
            reset = "\033[0m"

            print("\n📌 Resultado del modelo:")
            print(f"Sentimiento: {colores.get(sentimiento, '')}{sentimiento}{reset}")
            print("Probabilidades:")
            for k, v in resultado["probabilidades"].items():
                print(f"  - {k}: {v:.4f}")

        except Exception as e:
            print("⚠ ERROR al clasificar:", e)
