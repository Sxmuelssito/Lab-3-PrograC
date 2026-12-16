"""Extracción de características de una fruta ya recortada."""

import cv2
import numpy as np

from src.config import BINS_HSV, TAMANO_PIXELES

CONJUNTOS = ["pixeles", "color_forma", "todas"]

NOMBRES_FORMA = ["circularidad", "excentricidad", "relacion_aspecto", "solidez", "extension"] + \
                [f"hu_{i + 1}" for i in range(7)]


class ExtractorCaracteristicas:
    """Convierte la fruta recortada en vectores de números que el clasificador puede usar."""

    def pixeles(self, recorte: np.ndarray) -> np.ndarray:
        """Imagen reducida a 32 x 32 y aplanada: 32·32·3 = 3072 valores entre 0 y 1."""
        pequena = cv2.resize(recorte, (TAMANO_PIXELES, TAMANO_PIXELES), interpolation=cv2.INTER_AREA)
        return pequena.reshape(-1).astype(np.float32) / 255

    def color(self, recorte: np.ndarray, mascara: np.ndarray) -> np.ndarray:
        """Histogramas de tono (H), saturación (S) y valor (V), solo con los píxeles de la fruta."""
        hsv = cv2.cvtColor(recorte, cv2.COLOR_RGB2HSV)
        rangos = [180, 256, 256]                                  # OpenCV guarda el tono entre 0 y 179
        histogramas = []
        for canal in range(3):
            h = cv2.calcHist([hsv], [canal], mascara, [BINS_HSV[canal]], [0, rangos[canal]]).ravel()
            histogramas.append(h / max(h.sum(), 1))               # proporción de píxeles en cada intervalo
        return np.concatenate(histogramas).astype(np.float32)

    def forma(self, mascara: np.ndarray) -> np.ndarray:
        """Descriptores geométricos y momentos de Hu (no dependen del tamaño ni de la rotación)."""
        contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contornos:
            return np.zeros(len(NOMBRES_FORMA), np.float32)
        contorno = max(contornos, key=cv2.contourArea)
        area = cv2.contourArea(contorno)
        perimetro = cv2.arcLength(contorno, True)
        circularidad = 4 * np.pi * area / perimetro**2 if perimetro > 0 else 0

        # Excentricidad con PCA de las coordenadas de la fruta: cociente entre los dos ejes principales
        filas, columnas = np.nonzero(mascara)
        coordenadas = np.column_stack([columnas, filas]).astype(np.float64)
        valores_propios = np.linalg.eigvalsh(np.cov(coordenadas, rowvar=False)) if len(filas) > 2 else [1, 1]
        excentricidad = np.sqrt(1 - min(valores_propios) / max(valores_propios)) if max(valores_propios) > 0 else 0

        _, _, ancho, alto = cv2.boundingRect(contorno)
        relacion_aspecto = max(ancho, alto) / max(min(ancho, alto), 1)
        envolvente = cv2.contourArea(cv2.convexHull(contorno))
        solidez = area / envolvente if envolvente > 0 else 0
        extension = area / (ancho * alto) if ancho * alto > 0 else 0

        hu = cv2.HuMoments(cv2.moments(mascara, binaryImage=True)).ravel()
        hu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)          # escala logarítmica (valores muy pequeños)
        return np.array([circularidad, excentricidad, relacion_aspecto, solidez, extension, *hu], np.float32)

    def extraer(self, recorte: np.ndarray, mascara: np.ndarray) -> dict[str, np.ndarray]:
        """Los tres conjuntos de características que se comparan en los experimentos."""
        pixeles = self.pixeles(recorte)
        color_forma = np.concatenate([self.color(recorte, mascara), self.forma(mascara)])
        return {"pixeles": pixeles, "color_forma": color_forma,
                "todas": np.concatenate([pixeles, color_forma])}
