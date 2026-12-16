"""Une la segmentación y la extracción de características en un solo paso."""

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from src.caracteristicas import CONJUNTOS, ExtractorCaracteristicas
from src.config import CARPETA_IMAGENES
from src.segmentacion import ResultadoSegmentacion, SegmentadorFruta


def leer_imagen(ruta: Path | str) -> np.ndarray:
    """Lee una imagen del disco en formato RGB."""
    imagen = cv2.imread(str(ruta))
    if imagen is None:
        raise FileNotFoundError(f"No se pudo leer la imagen {ruta}")
    return cv2.cvtColor(imagen, cv2.COLOR_BGR2RGB)


class ProcesadorImagenes:
    """Imagen -> fruta segmentada -> vectores de características."""

    def __init__(self, metodo_segmentacion: str = "distancia_al_blanco"):
        self.segmentador = SegmentadorFruta(metodo_segmentacion)
        self.extractor = ExtractorCaracteristicas()

    def procesar(self, imagen_rgb: np.ndarray) -> tuple[ResultadoSegmentacion, dict[str, np.ndarray]]:
        resultado = self.segmentador.segmentar(imagen_rgb)
        return resultado, self.extractor.extraer(resultado.recorte, resultado.mascara_recorte)

    def procesar_indice(self, indice: pd.DataFrame) -> dict[str, np.ndarray]:
        """Procesa todas las imágenes del índice y devuelve una matriz por conjunto de características."""
        vectores = {conjunto: [] for conjunto in CONJUNTOS}
        recortes = []
        for numero, ruta in enumerate(indice["ruta"]):
            resultado, caracteristicas = self.procesar(leer_imagen(CARPETA_IMAGENES / ruta))
            for conjunto in CONJUNTOS:
                vectores[conjunto].append(caracteristicas[conjunto])
            recortes.append(resultado.recorte)
            if (numero + 1) % 2000 == 0:
                print(f"  {numero + 1} / {len(indice)} imágenes procesadas")
        matrices = {conjunto: np.vstack(vectores[conjunto]) for conjunto in CONJUNTOS}
        matrices["recortes"] = np.stack(recortes)
        return matrices
