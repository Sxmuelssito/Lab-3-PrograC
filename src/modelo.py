"""Modelos: el clasificador de frutas y el modelo de apariencia (PCA sobre los píxeles)."""

import warnings
from pathlib import Path

import joblib
import numpy as np
from sklearn.decomposition import PCA
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.config import PERCENTIL_ANOMALIA, SEMILLA, TAMANO_PIXELES

warnings.filterwarnings("ignore", category=FutureWarning)      # avisos de versiones futuras de scikit-learn


class ModeloGuardable:
    """Comportamiento común: guardar y cargar el modelo entrenado en disco."""

    def guardar(self, ruta: Path) -> None:
        ruta.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, ruta)

    @staticmethod
    def cargar(ruta: Path):
        return joblib.load(ruta)


class ClasificadorFrutas(ModeloGuardable):
    """Estandarización + PCA (opcional) + KNN o SVM."""

    def __init__(self, conjunto: str = "color_forma", n_componentes: int | None = 20,
                 clasificador: str = "knn", balancear: bool = True, n_vecinos: int = 5):
        self.conjunto = conjunto
        self.n_componentes = n_componentes
        self.clasificador = clasificador
        self.balancear = balancear          # solo aplica al SVM
        self.n_vecinos = n_vecinos          # solo aplica a KNN
        self.modelo = self._construir()

    def _construir(self) -> Pipeline:
        pasos = [("escalado", StandardScaler())]           # cada variable con media 0 y desviación 1
        if self.n_componentes is not None:
            pasos.append(("pca", PCA(n_components=self.n_componentes, random_state=SEMILLA)))
        if self.clasificador == "knn":
            pasos.append(("clasificador", KNeighborsClassifier(n_neighbors=self.n_vecinos)))
        else:
            pasos.append(("clasificador", SVC(kernel="rbf", probability=True, random_state=SEMILLA,
                                              class_weight="balanced" if self.balancear else None)))
        return Pipeline(pasos)

    @property
    def pca(self) -> PCA | None:
        return self.modelo.named_steps.get("pca")

    @property
    def clases(self) -> np.ndarray:
        return self.modelo.classes_

    def entrenar(self, X: np.ndarray, y: np.ndarray) -> "ClasificadorFrutas":
        self.modelo.fit(X, y)
        self.umbral_distancia = None
        if self.pca is not None:
            # Distancia de cada fruta de entrenamiento a su vecina más cercana (sin contarse a sí misma)
            Z = self.proyectar(X)
            self.vecinos = NearestNeighbors(n_neighbors=2).fit(Z)
            distancias = self.vecinos.kneighbors(Z)[0][:, 1]
            self.umbral_distancia = float(np.percentile(distancias, PERCENTIL_ANOMALIA))
        return self

    def distancia_vecino(self, X: np.ndarray) -> np.ndarray:
        """Distancia, en el espacio PCA, a la imagen de entrenamiento más parecida."""
        return self.vecinos.kneighbors(self.proyectar(X), n_neighbors=1)[0][:, 0]

    def predecir(self, X: np.ndarray) -> np.ndarray:
        return self.modelo.predict(X)

    def probabilidades(self, X: np.ndarray) -> np.ndarray:
        return self.modelo.predict_proba(X)

    def proyectar(self, X: np.ndarray) -> np.ndarray:
        """Coordenadas de las muestras en el espacio de componentes principales."""
        return self.pca.transform(self.modelo.named_steps["escalado"].transform(X))


class ModeloApariencia(ModeloGuardable):
    """PCA sobre los píxeles de las frutas: eigenfrutas, reconstrucción y detección de anomalías."""

    def __init__(self, n_componentes: int = 50):
        self.n_componentes = n_componentes
        self.pca = PCA(n_components=n_componentes, random_state=SEMILLA)
        self.umbral = None

    def entrenar(self, X_pixeles: np.ndarray) -> "ModeloApariencia":
        self.pca.fit(X_pixeles)
        # Umbral de anomalía: el 99 % de las frutas de entrenamiento tiene un error menor que este valor
        self.umbral = float(np.percentile(self.error_reconstruccion(X_pixeles), PERCENTIL_ANOMALIA))
        return self

    def reconstruir(self, X_pixeles: np.ndarray, n: int | None = None) -> np.ndarray:
        """Reconstruye las imágenes usando solo los primeros n componentes (x ≈ media + Σ z_i · v_i)."""
        n = self.n_componentes if n is None else n
        Z = self.pca.transform(X_pixeles)[:, :n]
        return np.clip(Z @ self.pca.components_[:n] + self.pca.mean_, 0, 1)

    def error_reconstruccion(self, X_pixeles: np.ndarray) -> np.ndarray:
        """Error cuadrático medio entre la imagen y su reconstrucción con todos los componentes."""
        return ((X_pixeles - self.reconstruir(X_pixeles)) ** 2).mean(axis=1)

    def es_anomalia(self, X_pixeles: np.ndarray) -> np.ndarray:
        return self.error_reconstruccion(X_pixeles) > self.umbral

    def como_imagen(self, vector: np.ndarray) -> np.ndarray:
        """Convierte un vector de 3072 valores en una imagen de 32 x 32 x 3."""
        return vector.reshape(TAMANO_PIXELES, TAMANO_PIXELES, 3)

    def eigenfrutas(self, cantidad: int = 10) -> list[np.ndarray]:
        """Los primeros componentes principales mostrados como imágenes (reescalados a 0-1)."""
        imagenes = []
        for componente in self.pca.components_[:cantidad]:
            imagen = self.como_imagen(componente)
            imagenes.append((imagen - imagen.min()) / (imagen.max() - imagen.min()))
        return imagenes
