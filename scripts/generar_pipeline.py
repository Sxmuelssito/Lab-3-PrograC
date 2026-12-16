"""Genera el diagrama del pipeline (resultados/pipeline.png) con imágenes reales de cada etapa.

Uso:  python scripts/generar_pipeline.py      (después de ejecutar experimentos.py)
"""

import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import CARPETA_EJEMPLOS, CARPETA_RESULTADOS, CONFIGURACION_FINAL, NOMBRES_FRUTAS
from src.procesador import leer_imagen
from src.servicio import ServicioClasificacion

azul, naranjo, gris, verde = "#257de0", "#f47230", "#6b6b6b", "#2a9d5c"


TEXTO_CANAL = {"otsu_saturacion": "Filtro gaussiano 5×5\nRGB → HSV, canal S\n(saturación)",
               "distancia_al_blanco": "Filtro gaussiano 5×5\ncanal = 255 − mín(R, G, B)\n(distancia al blanco)",
               "otsu_gris": "Filtro gaussiano 5×5\nescala de grises invertida"}


def caja(fig, x, y, ancho, alto, titulo, texto, color):
    fig.patches.append(FancyBboxPatch((x, y), ancho, alto, boxstyle="round,pad=0.004,rounding_size=0.01",
                                      transform=fig.transFigure, facecolor="none", edgecolor=color, linewidth=2,
                                      zorder=-1))
    fig.text(x + ancho / 2, y + alto - 0.012, titulo, ha="center", va="top", fontsize=10.5, weight="bold", color=color)
    fig.text(x + ancho / 2, y + 0.008, texto, ha="center", va="bottom", fontsize=8, color="#333333", linespacing=1.3)


def imagen(fig, x, y, ancho, alto, datos, cmap=None):
    eje = fig.add_axes([x, y, ancho, alto])
    eje.imshow(datos, cmap=cmap)
    eje.set_xticks([])
    eje.set_yticks([])
    return eje


def flecha(fig, inicio, fin, color=gris, texto=None):
    fig.patches.append(FancyArrowPatch(inicio, fin, transform=fig.transFigure, arrowstyle="-|>",
                                       mutation_scale=16, linewidth=1.8, color=color))
    if texto:
        fig.text((inicio[0] + fin[0]) / 2, (inicio[1] + fin[1]) / 2 + 0.012, texto, ha="center", fontsize=7.5, color=color)


def main() -> None:
    ejemplo = sorted(CARPETA_EJEMPLOS.glob("*kiwi*"))[0]
    servicio = ServicioClasificacion()
    foto = leer_imagen(ejemplo)
    r = servicio.analizar(foto)
    s = r.segmentacion
    con_contorno = s.original.copy()
    cv2.drawContours(con_contorno, [s.contorno], -1, (244, 114, 48), 2)

    fig = plt.figure(figsize=(18, 10.5))
    fig.text(0.5, 0.975, "Pipeline del clasificador de frutas", ha="center", fontsize=17, weight="bold")
    fig.text(0.5, 0.947, "Cada caja muestra el resultado real de esa etapa para una imagen de kiwi del conjunto de prueba",
             ha="center", fontsize=10, color=gris)

    # ---- Fila 1: visión por computador ----
    fig.text(0.012, 0.905, "1  Visión por computador (OpenCV)", fontsize=12, weight="bold", color=azul)
    ancho, alto, y = 0.15, 0.34, 0.545
    xs = [0.012, 0.21, 0.408, 0.606, 0.804]
    etapas = [
        ("Entrada", "Foto RGB\nmatriz H × W × 3 (uint8)", s.original, None),
        ("Preprocesamiento", TEXTO_CANAL[CONFIGURACION_FINAL["metodo_segmentacion"]], s.canal, "gray"),
        ("Umbral de Otsu", f"Umbral automático = {s.umbral:.0f}\nmáscara binaria H × W", s.mascara_inicial, "gray"),
        ("Morfología + contorno", "Apertura y cierre (elipse 5×5)\ncontorno más grande, relleno", con_contorno, None),
        ("Recorte", "Cuadrado alrededor de la fruta,\nfondo blanco, 100 × 100 × 3", s.recorte, None),
    ]
    for x, (titulo, texto, datos, cmap) in zip(xs, etapas):
        caja(fig, x, y, ancho, alto, titulo, texto, azul)
        imagen(fig, x + 0.02, y + 0.085, ancho - 0.04, alto - 0.13, datos, cmap)
    for i in range(4):
        flecha(fig, (xs[i] + ancho + 0.004, y + alto / 2), (xs[i + 1] - 0.004, y + alto / 2), azul)

    # ---- Fila 2: características, PCA y clasificación ----
    fig.text(0.012, 0.495, "2  Características, PCA y clasificación (NumPy, scikit-learn)", fontsize=12, weight="bold",
             color=naranjo)
    y2, alto2 = 0.215, 0.255
    caja(fig, 0.012, y2, 0.19, alto2, "Características (46 valores)",
         "Histogramas HSV: 18 + 8 + 8 = 34\nForma: circularidad, excentricidad,\nrelación de aspecto, solidez,\nextensión y 7 momentos de Hu = 12", naranjo)
    eje = fig.add_axes([0.03, y2 + 0.105, 0.155, 0.1])
    eje.bar(range(18), r.caracteristicas["color_forma"][:18], color=naranjo)
    eje.set_title("histograma de tono (H)", fontsize=7.5)
    eje.set_xticks([])
    eje.set_yticks([])

    caja(fig, 0.235, y2, 0.16, alto2, "Estandarización + PCA",
         "z = (x − media) / desviación\nPCA: 46 → 20 componentes\n(proyección Z = z · Vᵀ)", naranjo)
    matriz = fig.add_axes([0.255, y2 + 0.1, 0.12, 0.11])
    matriz.imshow(servicio.clasificador.pca.components_, cmap="RdBu", aspect="auto")
    matriz.set_title("matriz V (20 × 46)", fontsize=7.5)
    matriz.set_xticks([])
    matriz.set_yticks([])

    k = CONFIGURACION_FINAL["n_vecinos"]
    caja(fig, 0.428, y2, 0.15, alto2, f"Clasificador KNN (k = {k})",
         f"Busca las {k} imágenes de entrenamiento\nmás cercanas en el espacio PCA\n(9.741 imágenes, 8 frutas)", naranjo)
    fig.text(0.503, y2 + 0.14, f"votos de los\n{k} vecinos", ha="center", fontsize=11, color=naranjo, weight="bold")

    caja(fig, 0.611, y2, 0.17, alto2, "Salida", "Fruta reconocida y su confianza", verde)
    probabilidades = sorted(r.probabilidades.items(), key=lambda par: par[1])
    eje = fig.add_axes([0.665, y2 + 0.045, 0.1, 0.15])
    eje.barh([NOMBRES_FRUTAS[f] for f, _ in probabilidades], [p for _, p in probabilidades], color=verde)
    eje.tick_params(labelsize=7)
    eje.set_xlim(0, 1)
    eje.set_title(f"{NOMBRES_FRUTAS[r.fruta]}: {max(r.probabilidades.values()):.0%}", fontsize=9, weight="bold")

    flecha(fig, (0.84, 0.545), (0.107, y2 + alto2 + 0.004), gris, "")
    for x0, x1 in [(0.202, 0.235), (0.395, 0.428), (0.578, 0.611)]:
        flecha(fig, (x0 + 0.003, y2 + alto2 / 2), (x1 - 0.003, y2 + alto2 / 2), naranjo)

    # ---- Rama 3: modelo de apariencia y anomalías ----
    fig.text(0.81, 0.495, "3  PCA de apariencia", fontsize=12, weight="bold", color=verde)
    caja(fig, 0.81, 0.04, 0.178, 0.43, "Eigenfrutas y anomalías",
         "Píxeles 32×32×3 = 3072 valores\nPCA: 3072 → 50 componentes\nreconstrucción x̂ = media + Σ zᵢ vᵢ\n"
         f"error = {r.error_reconstruccion:.4f}  (umbral {servicio.apariencia.umbral:.4f})\n"
         f"desconocido si error > umbral\no si está lejos de toda fruta (espacio PCA)\n"
         f"→ {'¡objeto desconocido!' if r.es_anomalia else 'fruta conocida'}", verde)
    caras = servicio.apariencia.eigenfrutas(4)
    for i, cara in enumerate(caras):
        imagen(fig, 0.818 + i * 0.042, 0.33, 0.038, 0.07, cara)
    fig.text(0.899, 0.405, "primeras 4 eigenfrutas", ha="center", fontsize=7.5)
    original = servicio.apariencia.como_imagen(r.caracteristicas["pixeles"])
    reconstruida = servicio.apariencia.como_imagen(servicio.apariencia.reconstruir(r.caracteristicas["pixeles"][None])[0])
    imagen(fig, 0.84, 0.19, 0.055, 0.1, original)
    imagen(fig, 0.905, 0.19, 0.055, 0.1, reconstruida)
    fig.text(0.867, 0.295, "original", ha="center", fontsize=7.5)
    fig.text(0.932, 0.295, "reconstruida", ha="center", fontsize=7.5)
    flecha(fig, (0.95, 0.545), (0.95, 0.474), verde)

    # ---- Nota de entrenamiento ----
    fig.patches.append(FancyBboxPatch((0.012, 0.04), 0.766, 0.13, boxstyle="round,pad=0.004,rounding_size=0.01",
                                      transform=fig.transFigure, facecolor="#f4f4f4", edgecolor=gris, linewidth=1,
                                      linestyle="--"))
    fig.text(0.022, 0.15, "Entrenamiento (experimentos.py, ejecutado en el servidor UCN)", fontsize=10.5, weight="bold",
             color=gris, va="top")
    fig.text(0.022, 0.118, "14.121 imágenes de Fruits-360 → mismo procesamiento de las filas 1 y 2 → tabla de características (NumPy / Pandas)\n"
             "→ comparación de 3 conjuntos de características × KNN/SVM × 2 a 200 componentes, 3 métodos de segmentación,\n"
             "número de vecinos, variedades nunca vistas y detección de anomalías → se guarda el mejor modelo (modelos/*.joblib).",
             fontsize=8.5, va="top", color="#333333", linespacing=1.5)

    CARPETA_RESULTADOS.mkdir(exist_ok=True)
    fig.savefig(CARPETA_RESULTADOS / "pipeline.png", dpi=130)
    print(f"Diagrama guardado en {CARPETA_RESULTADOS / 'pipeline.png'}")


if __name__ == "__main__":
    main()
