"""Visión por computador: separar la fruta del fondo y recortarla."""

from dataclasses import dataclass

import cv2
import numpy as np

from src.config import TAMANO_RECORTE

METODOS = ["distancia_al_blanco", "otsu_gris", "otsu_saturacion"]


@dataclass
class ResultadoSegmentacion:
    """Guarda cada etapa intermedia, para poder mostrarlas en la aplicación."""

    original: np.ndarray        # imagen de entrada (RGB)
    canal: np.ndarray           # canal usado para separar fruta y fondo (escala de grises)
    umbral: float               # umbral elegido por Otsu
    mascara_inicial: np.ndarray # resultado de la umbralización
    mascara: np.ndarray         # máscara final (después de morfología y contorno principal)
    contorno: np.ndarray | None # contorno de la fruta
    recorte: np.ndarray         # fruta recortada sobre fondo blanco, TAMANO_RECORTE x TAMANO_RECORTE
    mascara_recorte: np.ndarray # máscara del recorte
    encontrada: bool            # False si no se encontró ningún objeto


class SegmentadorFruta:
    """Separa la fruta del fondo claro con umbralización de Otsu y operaciones morfológicas."""

    def __init__(self, metodo: str = "distancia_al_blanco", tamano_maximo: int = 400):
        if metodo not in METODOS:
            raise ValueError(f"Método desconocido: {metodo}. Opciones: {METODOS}")
        self.metodo = metodo
        self.tamano_maximo = tamano_maximo
        self.nucleo = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def segmentar(self, imagen_rgb: np.ndarray) -> ResultadoSegmentacion:
        imagen = self._reducir(imagen_rgb)
        suavizada = cv2.GaussianBlur(imagen, (5, 5), 0)          # filtro gaussiano: menos ruido
        canal = self._canal(suavizada)
        umbral, mascara_inicial = cv2.threshold(canal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # Apertura: borra puntos sueltos. Cierre: tapa agujeros pequeños dentro de la fruta.
        mascara = cv2.morphologyEx(mascara_inicial, cv2.MORPH_OPEN, self.nucleo)
        mascara = cv2.morphologyEx(mascara, cv2.MORPH_CLOSE, self.nucleo, iterations=2)

        contornos, _ = cv2.findContours(mascara, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not contornos:
            vacia = np.zeros(imagen.shape[:2], np.uint8)
            blanco = np.full((TAMANO_RECORTE, TAMANO_RECORTE, 3), 255, np.uint8)
            return ResultadoSegmentacion(imagen, canal, umbral, mascara_inicial, vacia, None, blanco,
                                         np.zeros((TAMANO_RECORTE, TAMANO_RECORTE), np.uint8), False)

        # La fruta es el contorno más grande; se rellena por dentro (incluye brillos y semillas)
        contorno = max(contornos, key=cv2.contourArea)
        mascara = np.zeros(imagen.shape[:2], np.uint8)
        cv2.drawContours(mascara, [contorno], -1, 255, thickness=cv2.FILLED)

        recorte, mascara_recorte = self._recortar(imagen, mascara, contorno)
        return ResultadoSegmentacion(imagen, canal, umbral, mascara_inicial, mascara, contorno,
                                     recorte, mascara_recorte, True)

    def _reducir(self, imagen: np.ndarray) -> np.ndarray:
        """Achica las fotos grandes (las de celular) para procesarlas rápido."""
        alto, ancho = imagen.shape[:2]
        escala = self.tamano_maximo / max(alto, ancho)
        if escala < 1:
            imagen = cv2.resize(imagen, (int(ancho * escala), int(alto * escala)), interpolation=cv2.INTER_AREA)
        return imagen

    def _canal(self, imagen: np.ndarray) -> np.ndarray:
        """Canal en el que la fruta se ve clara y el fondo oscuro."""
        if self.metodo == "otsu_gris":
            return 255 - cv2.cvtColor(imagen, cv2.COLOR_RGB2GRAY)
        if self.metodo == "otsu_saturacion":
            return cv2.cvtColor(imagen, cv2.COLOR_RGB2HSV)[:, :, 1]
        # Distancia al blanco: el fondo blanco tiene R, G y B altos; la fruta tiene al menos uno bajo
        # (las amarillas tienen poco azul, las rojas poco verde, las oscuras todo bajo).
        return 255 - imagen.min(axis=2)

    def _recortar(self, imagen: np.ndarray, mascara: np.ndarray, contorno: np.ndarray):
        """Recorte cuadrado alrededor de la fruta, con el fondo pintado de blanco."""
        x, y, ancho, alto = cv2.boundingRect(contorno)
        lado = int(max(ancho, alto) * 1.05) + 2
        centro_x, centro_y = x + ancho // 2, y + alto // 2

        fruta = np.where(mascara[:, :, None] > 0, imagen, 255).astype(np.uint8)
        borde = lado                                               # margen blanco por si el cuadrado se sale
        fruta = cv2.copyMakeBorder(fruta, borde, borde, borde, borde, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        mascara = cv2.copyMakeBorder(mascara, borde, borde, borde, borde, cv2.BORDER_CONSTANT, value=0)
        x0, y0 = centro_x - lado // 2 + borde, centro_y - lado // 2 + borde

        recorte = cv2.resize(fruta[y0:y0 + lado, x0:x0 + lado], (TAMANO_RECORTE, TAMANO_RECORTE),
                             interpolation=cv2.INTER_AREA)
        mascara_recorte = cv2.resize(mascara[y0:y0 + lado, x0:x0 + lado], (TAMANO_RECORTE, TAMANO_RECORTE),
                                     interpolation=cv2.INTER_NEAREST)
        return recorte, mascara_recorte
