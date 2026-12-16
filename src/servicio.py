"""Lógica de la aplicación: carga los modelos entrenados y analiza una imagen nueva."""

from dataclasses import dataclass

import numpy as np

from src.config import ARCHIVO_APARIENCIA, ARCHIVO_MODELO, CONFIGURACION_FINAL
from src.modelo import ClasificadorFrutas, ModeloApariencia
from src.procesador import ProcesadorImagenes
from src.segmentacion import ResultadoSegmentacion


@dataclass
class ResultadoClasificacion:
    segmentacion: ResultadoSegmentacion
    caracteristicas: dict[str, np.ndarray]
    fruta: str                          # fruta más probable
    probabilidades: dict[str, float]    # probabilidad de cada fruta
    error_reconstruccion: float
    confianza: float                    # probabilidad de la fruta más probable (votos de los vecinos)
    distancia_vecino: float             # distancia en el espacio PCA a la fruta de entrenamiento más parecida
    anomalia_pca: bool                  # el error de reconstrucción supera su umbral
    anomalia_distancia: bool            # la distancia al vecino más cercano supera su umbral
    es_anomalia: bool                   # True si no se parece a ninguna fruta conocida
    coordenadas_pca: np.ndarray         # posición en los primeros componentes del clasificador


class ServicioClasificacion:
    """Usa los modelos guardados por experimentos.py (no vuelve a entrenar)."""

    def __init__(self):
        self.clasificador = ClasificadorFrutas.cargar(ARCHIVO_MODELO)
        self.apariencia = ModeloApariencia.cargar(ARCHIVO_APARIENCIA)

    def analizar(self, imagen_rgb: np.ndarray, metodo_segmentacion: str | None = None) -> ResultadoClasificacion:
        procesador = ProcesadorImagenes(metodo_segmentacion or CONFIGURACION_FINAL["metodo_segmentacion"])
        segmentacion, caracteristicas = procesador.procesar(imagen_rgb)
        X = caracteristicas[self.clasificador.conjunto].reshape(1, -1)
        probabilidades = self.clasificador.probabilidades(X)[0]
        pixeles = caracteristicas["pixeles"].reshape(1, -1)
        error = float(self.apariencia.error_reconstruccion(pixeles)[0])
        confianza = float(probabilidades.max())
        distancia = float(self.clasificador.distancia_vecino(X)[0])
        anomalia_pca = error > self.apariencia.umbral
        anomalia_distancia = distancia > self.clasificador.umbral_distancia
        return ResultadoClasificacion(
            segmentacion=segmentacion,
            caracteristicas=caracteristicas,
            fruta=str(self.clasificador.clases[np.argmax(probabilidades)]),
            probabilidades=dict(zip(self.clasificador.clases, probabilidades.round(4))),
            error_reconstruccion=error,
            confianza=confianza,
            distancia_vecino=distancia,
            anomalia_pca=anomalia_pca,
            anomalia_distancia=anomalia_distancia,
            es_anomalia=anomalia_pca or anomalia_distancia or not segmentacion.encontrada,
            coordenadas_pca=self.clasificador.proyectar(X)[0],
        )
