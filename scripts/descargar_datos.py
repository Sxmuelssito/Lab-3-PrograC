"""Parte 1: descarga el subconjunto de Fruits-360 y crea el índice de imágenes.

Uso (desde la carpeta del proyecto):
    python scripts/descargar_datos.py

Requiere git instalado. Descarga solo las variedades elegidas (≈100 MB), no el conjunto completo.
Si se vuelve a ejecutar, solo descarga las variedades que falten.
"""

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import (ARCHIVO_INDICE, CARPETA_EJEMPLOS, CARPETA_IMAGENES, DESCONOCIDOS, FRUTAS,
                        NOMBRES_DESCONOCIDOS, REPOSITORIO_FRUITS360)


def variedades_necesarias() -> list[tuple[str, str, str, str]]:
    """(carpeta en Fruits-360, variedad, conjunto, etiqueta) de todo lo que necesita el proyecto."""
    lista = []
    for original, conjunto in [("Training", "entrenamiento"), ("Test", "prueba")]:
        for fruta, variedades in FRUTAS.items():
            lista += [(original, variedad, conjunto, fruta) for variedad in variedades]
    lista += [("Test", variedad, "desconocido", "desconocido") for variedad in DESCONOCIDOS]
    return lista


def prefijo(variedad: str) -> str:
    return variedad.replace(" ", "_") + "_"


def ya_descargada(conjunto: str, etiqueta: str, variedad: str) -> bool:
    carpeta = CARPETA_IMAGENES / conjunto / etiqueta
    return carpeta.exists() and any(carpeta.glob(prefijo(variedad) + "*.jpg"))


def descargar(faltantes: list, destino: Path) -> None:
    """Clona el repositorio sin bajar las imágenes y luego pide solo las carpetas que faltan."""
    print(f"Descargando {len(faltantes)} carpetas de Fruits-360...")
    subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse",
                    REPOSITORIO_FRUITS360, str(destino)], check=True)
    carpetas = [f"/{original}/{variedad}" for original, variedad, _, _ in faltantes]
    subprocess.run(["git", "sparse-checkout", "set", "--no-cone"] + carpetas, cwd=destino, check=True)

    print("Copiando imágenes a datos/frutas ...")
    for original, variedad, conjunto, etiqueta in faltantes:
        carpeta = CARPETA_IMAGENES / conjunto / etiqueta
        carpeta.mkdir(parents=True, exist_ok=True)
        for imagen in (destino / original / variedad).glob("*.jpg"):
            shutil.copy(imagen, carpeta / (prefijo(variedad) + imagen.name))


def crear_indice() -> pd.DataFrame:
    """Tabla con una fila por imagen: ruta, etiqueta, variedad y conjunto."""
    filas = []
    for _, variedad, conjunto, etiqueta in variedades_necesarias():
        for imagen in sorted((CARPETA_IMAGENES / conjunto / etiqueta).glob(prefijo(variedad) + "*.jpg")):
            filas.append({"ruta": f"{conjunto}/{etiqueta}/{imagen.name}", "fruta": etiqueta,
                          "variedad": variedad, "conjunto": conjunto})
    return pd.DataFrame(filas)


def copiar_ejemplos(indice: pd.DataFrame) -> None:
    """Copia una imagen de prueba de cada fruta y dos objetos desconocidos para la aplicación."""
    CARPETA_EJEMPLOS.mkdir(exist_ok=True)
    elegidas = indice[indice["conjunto"] == "prueba"].groupby("fruta").nth(40)
    desconocidos = indice[indice["variedad"].isin(["Cauliflower 1", "Ginger 1"])]
    desconocidas = desconocidos.groupby("variedad").nth(10)
    for _, fila in pd.concat([elegidas, desconocidas]).iterrows():
        nombre = fila["fruta"] if fila["fruta"] != "desconocido" else NOMBRES_DESCONOCIDOS[fila["variedad"]]
        shutil.copy(CARPETA_IMAGENES / fila["ruta"], CARPETA_EJEMPLOS / f"ejemplo_{nombre}.jpg")


def main() -> None:
    faltantes = [v for v in variedades_necesarias() if not ya_descargada(v[2], v[3], v[1])]
    if faltantes:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temporal:
            descargar(faltantes, Path(temporal) / "fruits360")
    else:
        print("Todas las imágenes ya estaban descargadas.")

    indice = crear_indice()
    indice.to_csv(ARCHIVO_INDICE, index=False)
    copiar_ejemplos(indice)
    print("\nImágenes por fruta:")
    print(indice.groupby(["fruta", "conjunto"]).size().unstack(fill_value=0))
    print(f"\nTotal: {len(indice)} imágenes. Índice guardado en {ARCHIVO_INDICE}")


if __name__ == "__main__":
    main()
