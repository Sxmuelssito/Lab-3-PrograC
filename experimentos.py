"""Parte 3: experimentación (se ejecuta en el servidor UCN).

Uso:
    python experimentos.py            (todo, ≈15 minutos)
    python experimentos.py --rapido   (solo entrena y evalúa el modelo final, ≈1 minuto)

1. Procesa todas las imágenes (segmentación + características) y guarda el resultado.
2. Compara alternativas: conjuntos de características, con y sin PCA, número de componentes,
   KNN vs SVM, métodos de segmentación y balanceo de clases.
3. Evalúa la generalización a variedades nunca vistas y la detección de anomalías.
4. Entrena el modelo final y guarda todo en las carpetas modelos/ y resultados/.
"""

import platform
import socket
import sys
import time
from datetime import datetime

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.caracteristicas import CONJUNTOS
from src.config import (ARCHIVO_APARIENCIA, ARCHIVO_CARACTERISTICAS, ARCHIVO_INDICE, ARCHIVO_MODELO,
                        CARPETA_RESULTADOS, COMPONENTES_APARIENCIA, CONFIGURACION_FINAL, FRUTAS,
                        PERCENTIL_ANOMALIA)
from src.modelo import ClasificadorFrutas, ModeloApariencia
from src.procesador import ProcesadorImagenes
from src.segmentacion import METODOS

COMPONENTES = [2, 5, 10, 20, 30, 50, 100, 200, None]       # None = sin PCA


def cargar_datos(indice: pd.DataFrame, metodo: str) -> dict[str, np.ndarray]:
    """Procesa las imágenes una sola vez por método de segmentación (queda guardado en disco)."""
    archivo = ARCHIVO_CARACTERISTICAS.with_name(f"caracteristicas_{metodo}.npz")
    if archivo.exists():
        return dict(np.load(archivo))
    print(f"Procesando {len(indice)} imágenes con segmentación '{metodo}'...")
    datos = ProcesadorImagenes(metodo).procesar_indice(indice)
    np.savez_compressed(archivo, **datos)
    return datos


def evaluar(modelo: ClasificadorFrutas, X_ent, y_ent, X_pru, y_pru) -> dict:
    inicio = time.perf_counter()
    modelo.entrenar(X_ent, y_ent)
    tiempo_entrenamiento = time.perf_counter() - inicio
    inicio = time.perf_counter()
    prediccion = modelo.predecir(X_pru)
    tiempo_prediccion = time.perf_counter() - inicio
    return {"exactitud": accuracy_score(y_pru, prediccion),
            "f1_macro": f1_score(y_pru, prediccion, average="macro"),
            "tiempo_entrenamiento_s": tiempo_entrenamiento,
            "tiempo_prediccion_ms_por_imagen": 1000 * tiempo_prediccion / len(y_pru)}


def exactitud_variedades_nuevas(X, y, variedad, ent, pru, conjunto, n, clasificador, balancear,
                                n_vecinos=5) -> pd.DataFrame:
    """Entrena sin una variedad completa y prueba con ella, para cada variedad de las frutas con 2 o más."""
    filas = []
    for fruta, variedades in FRUTAS.items():
        if len(variedades) < 2:
            continue
        for fuera in variedades:
            entrenar = ent & (variedad != fuera)
            probar = (ent | pru) & (variedad == fuera)
            modelo = ClasificadorFrutas(conjunto, n, clasificador, balancear, n_vecinos).entrenar(X[entrenar], y[entrenar])
            filas.append({"fruta": fruta, "variedad_excluida": fuera, "imagenes": int(probar.sum()),
                          "exactitud": accuracy_score(y[probar], modelo.predecir(X[probar]))})
    return pd.DataFrame(filas)


def experimento_varianza(X: np.ndarray, conjunto: str) -> pd.DataFrame:
    n = min(300, X.shape[1])
    pca = PCA(n_components=n).fit(StandardScaler().fit_transform(X))
    return pd.DataFrame({"conjunto": conjunto, "componente": np.arange(1, n + 1),
                         "varianza_explicada": pca.explained_variance_ratio_,
                         "varianza_acumulada": np.cumsum(pca.explained_variance_ratio_)})


def main() -> None:
    inicio_total = time.perf_counter()
    CARPETA_RESULTADOS.mkdir(exist_ok=True)
    indice = pd.read_csv(ARCHIVO_INDICE)
    ent = (indice["conjunto"] == "entrenamiento").values
    pru = (indice["conjunto"] == "prueba").values
    desc = (indice["conjunto"] == "desconocido").values
    y = indice["fruta"].values
    final = CONFIGURACION_FINAL
    variedad = indice["variedad"].values
    rapido = "--rapido" in sys.argv

    datos = cargar_datos(indice, final["metodo_segmentacion"])

    if not rapido:
        # 1) Varianza explicada por los componentes principales
        print("\n[1] Varianza explicada")
        varianza = pd.concat([experimento_varianza(datos[c][ent], c) for c in CONJUNTOS])
        varianza.to_csv(CARPETA_RESULTADOS / "varianza_explicada.csv", index=False)
        for conjunto, tabla in varianza.groupby("conjunto"):
            for meta in (0.80, 0.90, 0.95):
                n = int((tabla["varianza_acumulada"] < meta).sum() + 1)
                print(f"  {conjunto}: {n} componentes explican el {int(meta * 100)} % de la varianza")

        # 2) Conjunto de características x clasificador x número de componentes
        print("\n[2] Comparación de configuraciones")
        filas = []
        for conjunto in CONJUNTOS:
            for clasificador in ["knn", "svm"]:
                for n in COMPONENTES:
                    if n is not None and n >= datos[conjunto].shape[1]:
                        continue
                    modelo = ClasificadorFrutas(conjunto, n, clasificador, final["balancear"])
                    r = evaluar(modelo, datos[conjunto][ent], y[ent], datos[conjunto][pru], y[pru])
                    filas.append({"conjunto": conjunto, "clasificador": clasificador,
                                  "n_componentes": "sin PCA" if n is None else n,
                                  "dimension": datos[conjunto].shape[1] if n is None else n, **r})
                    print(f"  {conjunto:12s} {clasificador} {str(n):5s} exactitud {r['exactitud']:.4f} "
                          f"entrenamiento {r['tiempo_entrenamiento_s']:.2f} s")
        pd.DataFrame(filas).to_csv(CARPETA_RESULTADOS / "comparacion_configuraciones.csv", index=False)

        # 3) Métodos de segmentación (con la configuración final)
        print("\n[3] Métodos de segmentación")
        filas = []
        for metodo in METODOS:
            d = cargar_datos(indice, metodo)
            Xm = d[final["conjunto"]]
            modelo = ClasificadorFrutas(final["conjunto"], final["n_componentes"], final["clasificador"], final["balancear"],
                                        final["n_vecinos"])
            r = evaluar(modelo, Xm[ent], y[ent], Xm[pru], y[pru])
            nuevas = exactitud_variedades_nuevas(Xm, y, variedad, ent, pru, final["conjunto"], final["n_componentes"],
                                                 final["clasificador"], final["balancear"], final["n_vecinos"])
            filas.append({"metodo_segmentacion": metodo, **r, "exactitud_variedades_nuevas": nuevas["exactitud"].mean()})
            print(f"  {metodo:20s} exactitud prueba {r['exactitud']:.4f}, variedades nuevas {nuevas['exactitud'].mean():.4f}")
        pd.DataFrame(filas).to_csv(CARPETA_RESULTADOS / "comparacion_segmentacion.csv", index=False)

        # 4) Generalización a una variedad nunca vista (la prueba más exigente)
        print("\n[4] Variedades nunca vistas")
        candidatos = [("color_forma", n, c) for c in ["knn", "svm"] for n in [5, 10, 20, 30, None]] + \
                     [("pixeles", 50, "svm"), ("todas", 50, "svm")]
        filas, detalle = [], []
        for conjunto, n, clasificador in candidatos:
            nuevas = exactitud_variedades_nuevas(datos[conjunto], y, variedad, ent, pru, conjunto, n, clasificador,
                                                 final["balancear"])
            etiqueta = "sin PCA" if n is None else n
            filas.append({"conjunto": conjunto, "clasificador": clasificador, "n_componentes": etiqueta,
                          "exactitud_variedades_nuevas": nuevas["exactitud"].mean()})
            if conjunto == final["conjunto"] and clasificador == final["clasificador"] and n in (final["n_componentes"], None):
                detalle.append(nuevas.assign(pca="con PCA" if n else "sin PCA"))
            print(f"  {conjunto:12s} {clasificador} {str(etiqueta):8s} exactitud promedio {nuevas['exactitud'].mean():.4f}")
        pd.DataFrame(filas).to_csv(CARPETA_RESULTADOS / "comparacion_variedades_nuevas.csv", index=False)
        pd.concat(detalle).to_csv(CARPETA_RESULTADOS / "variedades_nuevas.csv", index=False)

        X = datos[final["conjunto"]]

        # 5) Número de vecinos de KNN
        print("\n[5] Número de vecinos (KNN)")
        filas = []
        for k in [1, 3, 5, 7, 11, 15]:
            modelo = ClasificadorFrutas(final["conjunto"], final["n_componentes"], "knn", n_vecinos=k)
            r = evaluar(modelo, X[ent], y[ent], X[pru], y[pru])
            nuevas = exactitud_variedades_nuevas(X, y, variedad, ent, pru, final["conjunto"], final["n_componentes"],
                                                 "knn", True, k)
            filas.append({"n_vecinos": k, **r, "exactitud_variedades_nuevas": nuevas["exactitud"].mean()})
            print(f"  k={k:2d}: exactitud prueba {r['exactitud']:.4f}, variedades nuevas {nuevas['exactitud'].mean():.4f}")
        pd.DataFrame(filas).to_csv(CARPETA_RESULTADOS / "vecinos.csv", index=False)


    X = datos[final["conjunto"]]

    # 6) Modelo final
    print("\n[6] Modelo final")
    modelo = ClasificadorFrutas(final["conjunto"], final["n_componentes"], final["clasificador"], final["balancear"],
                                    final["n_vecinos"])
    modelo.entrenar(X[ent], y[ent])
    prediccion = modelo.predecir(X[pru])
    clases = modelo.clases
    pd.DataFrame(confusion_matrix(y[pru], prediccion, labels=clases), index=clases, columns=clases) \
        .to_csv(CARPETA_RESULTADOS / "matriz_confusion.csv")
    reporte = []
    for clase in clases:
        real, pred = y[pru] == clase, prediccion == clase
        reporte.append({"fruta": clase, "imagenes": int(real.sum()),
                        "precision": (real & pred).sum() / max(pred.sum(), 1),
                        "exhaustividad": (real & pred).sum() / max(real.sum(), 1)})
    pd.DataFrame(reporte).to_csv(CARPETA_RESULTADOS / "metricas_por_fruta.csv", index=False)
    errores = indice[pru].assign(prediccion=prediccion)
    errores[errores["fruta"] != errores["prediccion"]].to_csv(CARPETA_RESULTADOS / "errores.csv", index=False)
    print(f"  exactitud en prueba: {accuracy_score(y[pru], prediccion):.4f} "
          f"({(y[pru] != prediccion).sum()} errores de {pru.sum()})")

    # 7) Modelo de apariencia (PCA sobre píxeles) y detección de anomalías
    print("\n[7] Detección de anomalías con el error de reconstrucción")
    pixeles = datos["pixeles"]
    apariencia = ModeloApariencia(COMPONENTES_APARIENCIA).entrenar(pixeles[ent])
    error_frutas = apariencia.error_reconstruccion(pixeles[pru])
    error_desconocidos = apariencia.error_reconstruccion(pixeles[desc])
    pd.DataFrame({"tipo": ["fruta conocida"] * len(error_frutas) + ["objeto desconocido"] * len(error_desconocidos),
                  "detalle": list(y[pru]) + list(variedad[desc]),
                  "error_reconstruccion": np.concatenate([error_frutas, error_desconocidos])}) \
        .to_csv(CARPETA_RESULTADOS / "anomalias.csv", index=False)
    auc = roc_auc_score([0] * len(error_frutas) + [1] * len(error_desconocidos),
                        np.concatenate([error_frutas, error_desconocidos]))
    # Comparación de criterios: error de reconstrucción (PCA de píxeles), distancia al vecino más cercano
    # en el espacio PCA del clasificador, y ambos
    distancia_frutas = modelo.distancia_vecino(X[pru])
    distancia_desconocidos = modelo.distancia_vecino(X[desc])
    u_error, u_dist = apariencia.umbral, modelo.umbral_distancia
    criterios = {
        "Error de reconstrucción (PCA de píxeles) > umbral":
            (error_frutas > u_error, error_desconocidos > u_error),
        "Distancia al vecino más cercano (espacio PCA) > umbral":
            (distancia_frutas > u_dist, distancia_desconocidos > u_dist),
        "Cualquiera de los dos (criterio final)":
            ((error_frutas > u_error) | (distancia_frutas > u_dist),
             (error_desconocidos > u_error) | (distancia_desconocidos > u_dist)),
    }
    filas = [{"criterio": nombre, "falsas_alarmas": float(np.mean(f)), "desconocidos_detectados": float(np.mean(d))}
             for nombre, (f, d) in criterios.items()]
    pd.DataFrame(filas).to_csv(CARPETA_RESULTADOS / "anomalias_criterios.csv", index=False)
    resumen = {"umbral": u_error, "umbral_distancia": u_dist, "auc_pca": auc,
               "auc_distancia": roc_auc_score([0] * len(distancia_frutas) + [1] * len(distancia_desconocidos),
                                              np.concatenate([distancia_frutas, distancia_desconocidos]))}
    pd.DataFrame([resumen]).to_csv(CARPETA_RESULTADOS / "anomalias_resumen.csv", index=False)
    for fila in filas:
        print(f"  {fila['criterio']}: falsas alarmas {fila['falsas_alarmas']:.1%}, "
              f"desconocidos detectados {fila['desconocidos_detectados']:.1%}")
    print(f"  AUC error de reconstrucción {auc:.3f}, AUC distancia {resumen['auc_distancia']:.3f}")

    # Calidad de la reconstrucción según el número de componentes
    filas = []
    for n in [1, 2, 5, 10, 20, 30, 50]:
        reconstruidas = apariencia.reconstruir(pixeles[pru], n)
        filas.append({"n_componentes": n, "error_medio": float(((pixeles[pru] - reconstruidas) ** 2).mean()),
                      "varianza_acumulada": float(apariencia.pca.explained_variance_ratio_[:n].sum())})
    pd.DataFrame(filas).to_csv(CARPETA_RESULTADOS / "reconstruccion.csv", index=False)
    apariencia.guardar(ARCHIVO_APARIENCIA)

    # Proyección 2D de una muestra del entrenamiento (para la página Explorar PCA)
    muestra = np.flatnonzero(ent)[::5]
    Z = modelo.proyectar(X[muestra])
    pd.DataFrame({"pc1": Z[:, 0], "pc2": Z[:, 1], "pc3": Z[:, 2], "fruta": y[muestra]}) \
        .to_csv(CARPETA_RESULTADOS / "proyeccion_pca.csv", index=False)

    modelo.guardar(ARCHIVO_MODELO)

    # Registro de la ejecución: en qué equipo, cuándo y cuánto demoró (evidencia del uso del servidor UCN)
    import sklearn
    registro = {"equipo": socket.gethostname(), "sistema": platform.platform(), "python": platform.python_version(),
                "scikit_learn": sklearn.__version__, "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "modo": "rápido" if rapido else "completo", "imagenes": len(indice),
                "duracion_min": round((time.perf_counter() - inicio_total) / 60, 1)}
    pd.DataFrame([registro]).to_csv(CARPETA_RESULTADOS / "registro_ejecucion.csv", index=False)
    print(f"\nEjecutado en el equipo '{registro['equipo']}' ({registro['sistema']}) en {registro['duracion_min']} min")
    print(f"\nModelo guardado en {ARCHIVO_MODELO}. Resultados en {CARPETA_RESULTADOS}/")


if __name__ == "__main__":
    main()
