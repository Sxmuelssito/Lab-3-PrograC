"""Configuración general del proyecto: rutas, frutas y parámetros."""

from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
CARPETA_DATOS = RAIZ / "datos"
CARPETA_IMAGENES = CARPETA_DATOS / "frutas"
ARCHIVO_INDICE = CARPETA_DATOS / "indice_imagenes.csv"
ARCHIVO_CARACTERISTICAS = CARPETA_DATOS / "caracteristicas.npz"
CARPETA_MODELOS = RAIZ / "modelos"
ARCHIVO_MODELO = CARPETA_MODELOS / "modelo_final.joblib"
CARPETA_RESULTADOS = RAIZ / "resultados"
CARPETA_EJEMPLOS = RAIZ / "imagenes_ejemplo"

REPOSITORIO_FRUITS360 = "https://github.com/fruits-360/fruits-360-100x100"

# Cada fruta agrupa varias variedades de Fruits-360 (más variedad = el modelo generaliza mejor).
# Se excluyeron variedades en mal estado (naranjas secas, peras dañadas) o que se confunden
# con otra fruta (el limón Meyer es anaranjado).
FRUTAS = {
    "manzana": ["Apple Red 1", "Apple Red 2", "Apple Braeburn 1", "Apple Golden 1"],
    "platano": ["Banana 1", "Banana 2", "Banana 3"],
    "naranja": ["Orange 1"],
    "limon": ["Lemon 1"],
    "pera": ["Pear 1", "Pear 2"],
    "kiwi": ["Kiwi 1", "Kiwi 2", "Kiwi 3"],
    "frutilla": ["Strawberry 1", "Strawberry 2", "Strawberry 3"],
    "palta": ["Avocado 1", "Avocado 2", "Avocado Black 1"],
}

# Objetos que NO están entre las frutas anteriores: solo se usan para evaluar la detección de
# anomalías (imágenes "desconocidas"). Nunca se usan para entrenar.
DESCONOCIDOS = ["Cauliflower 1", "Corn 1", "Eggplant 1", "Ginger 1", "Onion 2", "Nut 1"]
NOMBRES_DESCONOCIDOS = {"Cauliflower 1": "coliflor", "Corn 1": "choclo", "Eggplant 1": "berenjena",
                        "Ginger 1": "jengibre", "Onion 2": "cebolla", "Nut 1": "nuez"}

NOMBRES_FRUTAS = {
    "manzana": "Manzana", "platano": "Plátano", "naranja": "Naranja", "limon": "Limón",
    "pera": "Pera", "kiwi": "Kiwi", "frutilla": "Frutilla", "palta": "Palta",
}

# Parámetros del procesamiento
TAMANO_RECORTE = 100        # la fruta recortada se lleva a 100 x 100 píxeles (igual que Fruits-360)
TAMANO_PIXELES = 32         # para el vector de píxeles se reduce a 32 x 32 (32·32·3 = 3072 valores)
BINS_HSV = (18, 8, 8)       # intervalos de los histogramas de tono, saturación y valor
SEMILLA = 42

# Configuración final elegida a partir de los experimentos (ver experimentos.py y la página Resultados)
CONFIGURACION_FINAL = {"conjunto": "color_forma", "n_componentes": 20, "clasificador": "knn",
                       "metodo_segmentacion": "otsu_saturacion", "balancear": True, "n_vecinos": 5}

# Modelo de apariencia: PCA sobre los píxeles (eigenfrutas, reconstrucción y detección de anomalías)
COMPONENTES_APARIENCIA = 50
PERCENTIL_ANOMALIA = 99      # umbrales de anomalía: percentil 99 de las frutas de entrenamiento
ARCHIVO_APARIENCIA = CARPETA_MODELOS / "modelo_apariencia.joblib"
