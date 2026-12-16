"""Aplicación Streamlit: Clasificador de frutas con visión por computador y PCA.

Ejecutar con:  streamlit run app.py
"""

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src import graficos
from src.config import (ARCHIVO_APARIENCIA, ARCHIVO_INDICE, ARCHIVO_MODELO, CARPETA_EJEMPLOS, CARPETA_RESULTADOS,
                        CONFIGURACION_FINAL, FRUTAS, NOMBRES_FRUTAS)
from src.caracteristicas import NOMBRES_FORMA
from src.procesador import leer_imagen
from src.segmentacion import METODOS, SegmentadorFruta
from src.servicio import ServicioClasificacion

st.set_page_config(page_title="Clasificador de frutas", page_icon="🍎", layout="wide")

EMOJIS = {"manzana": "🍎", "platano": "🍌", "naranja": "🍊", "limon": "🍋", "pera": "🍐",
          "kiwi": "🥝", "frutilla": "🍓", "palta": "🥑"}
NOMBRES_METODOS = {"otsu_saturacion": "Otsu en saturación HSV (final)", "distancia_al_blanco": "Otsu en distancia al blanco",
                   "otsu_gris": "Otsu en escala de grises"}


# ------------------------------------------------------------------ carga de datos (en caché)
@st.cache_resource
def servicio() -> ServicioClasificacion:
    return ServicioClasificacion()


@st.cache_data
def resultado(nombre: str) -> pd.DataFrame:
    return pd.read_csv(CARPETA_RESULTADOS / f"{nombre}.csv")


@st.cache_data
def imagenes_ejemplo() -> dict[str, np.ndarray]:
    return {ruta.stem.replace("ejemplo_", ""): leer_imagen(ruta) for ruta in sorted(CARPETA_EJEMPLOS.glob("*.jpg"))}


def porcentaje(valor: float, decimales: int = 1) -> str:
    return f"{valor * 100:.{decimales}f} %".replace(".", ",")


def faltan_modelos() -> bool:
    if ARCHIVO_MODELO.exists() and ARCHIVO_APARIENCIA.exists():
        return False
    st.error("No se encontraron los modelos entrenados. Ejecuta primero `python experimentos.py` "
             "(ver README.md).")
    return True


# ------------------------------------------------------------------ páginas
def pagina_inicio() -> None:
    st.title("🍎 Clasificador de frutas")
    st.markdown("#### Reconocimiento de frutas en fotografías mediante visión por computador y PCA")
    st.caption("Laboratorio 3 · Programación Científica · Universidad Católica del Norte · 2026")

    col1, col2 = st.columns([3, 2])
    with col1:
        st.subheader("El problema")
        st.markdown(
            "Reconocer automáticamente qué fruta aparece en una foto sirve, por ejemplo, para **cajas de "
            "autoservicio** de supermercado, **control de inventario** o **líneas de selección** de fruta. "
            "Es más difícil de lo que parece:\n"
            "- una misma fruta cambia de **forma, color, tamaño y posición** (hay manzanas rojas, verdes y amarillas);\n"
            "- la foto trae **fondo, sombras y brillos** que no son parte de la fruta;\n"
            "- una imagen pequeña de 32 × 32 píxeles ya tiene **3.072 números**, muchos de ellos redundantes.")
        st.subheader("Objetivos")
        st.markdown(
            "**General:** desarrollar una aplicación que reconozca el tipo de fruta en una fotografía, combinando "
            "visión por computador con análisis de componentes principales (PCA).\n\n"
            "**Específicos:**\n"
            "1. Separar la fruta del fondo (segmentación) y extraer características de color y forma.\n"
            "2. Reducir la dimensión de los datos con PCA y analizar la varianza explicada.\n"
            "3. Comparar clasificadores (KNN y SVM) con y sin PCA.\n"
            "4. Detectar imágenes que no son ninguna de las frutas conocidas mediante el error de reconstrucción de PCA.\n"
            "5. Construir esta aplicación para usar la solución y presentar el trabajo.")
    with col2:
        st.subheader("Los datos")
        st.markdown(
            "Se usó el conjunto público **Fruits-360** (Mureșan y Oltean, 2018): fotos de 100 × 100 píxeles de "
            "frutas sobre fondo blanco, tomadas mientras la fruta gira. Se eligieron **8 frutas**, juntando "
            "varias variedades de cada una, y **6 objetos que no son frutas de la lista** (coliflor, choclo, "
            "berenjena, jengibre, cebolla y nuez) solo para evaluar la detección de anomalías.")
        indice = pd.read_csv(ARCHIVO_INDICE)
        tabla = indice[indice["conjunto"] != "desconocido"].groupby(["fruta", "conjunto"]).size().unstack()
        tabla.index = [f"{EMOJIS[f]} {NOMBRES_FRUTAS[f]}" for f in tabla.index]
        tabla["variedades"] = [len(FRUTAS[f]) for f in indice[indice["conjunto"] != "desconocido"]
                               .groupby("fruta").size().index]
        st.dataframe(tabla.rename(columns={"entrenamiento": "Entrenamiento", "prueba": "Prueba",
                                           "variedades": "Variedades"}), width="stretch")
        st.caption(f"Total: {len(indice):,} imágenes".replace(",", "."))

    st.subheader("Ejemplos")
    ejemplos = imagenes_ejemplo()
    columnas = st.columns(len(ejemplos))
    for columna, (nombre, imagen) in zip(columnas, ejemplos.items()):
        columna.image(imagen, caption=NOMBRES_FRUTAS.get(nombre, f"{nombre} (no es fruta de la lista)"),
                      width="stretch")
    st.info("👉 Ve a **Clasificar una fruta** en el menú de la izquierda para probar la aplicación.")


def pagina_clasificar() -> None:
    st.title("🔍 Clasificar una fruta")
    st.markdown("Sube una foto de **una fruta sobre un fondo claro** (por ejemplo, una hoja blanca), "
                "tómala con la cámara o elige un ejemplo.")
    if faltan_modelos():
        return

    origen = st.radio("Imagen", ["Ejemplo", "Subir foto", "Tomar foto"], horizontal=True)
    imagen = None
    if origen == "Ejemplo":
        ejemplos = imagenes_ejemplo()
        elegido = st.selectbox("Ejemplo", list(ejemplos),
                               format_func=lambda n: NOMBRES_FRUTAS.get(n, f"{n} (no es fruta de la lista)"))
        imagen = ejemplos[elegido]
    else:
        archivo = st.file_uploader("Foto", type=["jpg", "jpeg", "png"]) if origen == "Subir foto" \
            else st.camera_input("Foto")
        if archivo is not None:
            datos = np.frombuffer(archivo.getvalue(), np.uint8)
            imagen = cv2.cvtColor(cv2.imdecode(datos, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if imagen is None:
        return

    with st.expander("⚙️ Parámetros"):
        metodo = st.selectbox("Método de segmentación", METODOS, format_func=NOMBRES_METODOS.get,
                              help="El método final es el que obtuvo mejores resultados en los experimentos.")
    r = servicio().analizar(imagen, metodo)
    apariencia = servicio().apariencia
    confianza = max(r.probabilidades.values())

    col1, col2 = st.columns([1, 2])
    col1.image(imagen, caption="Imagen de entrada", width="stretch")
    with col2:
        if r.es_anomalia:
            motivos = []
            if r.anomalia_pca:
                motivos.append(f"el error de reconstrucción de PCA ({r.error_reconstruccion:.4f}) supera el umbral "
                               f"({apariencia.umbral:.4f})")
            if r.anomalia_distancia:
                motivos.append(f"está lejos de todas las frutas de entrenamiento en el espacio PCA (distancia "
                               f"{r.distancia_vecino:.2f} > {servicio().clasificador.umbral_distancia:.2f})")
            if not r.segmentacion.encontrada:
                motivos.append("no se encontró ningún objeto en la imagen")
            st.warning(f"### ⚠️ No parece ninguna de las 8 frutas\nMotivo: {' y '.join(motivos)}. "
                       f"La fruta más parecida sería **{NOMBRES_FRUTAS[r.fruta]}**.")
        else:
            st.success(f"## {EMOJIS[r.fruta]} {NOMBRES_FRUTAS[r.fruta]} · {porcentaje(confianza, 0)} de confianza")
        st.altair_chart(graficos.barras_probabilidad(r.probabilidades), width="stretch")

    st.subheader("1. Paso a paso de la visión por computador")
    s = r.segmentacion
    con_contorno = s.original.copy()
    if s.contorno is not None:
        cv2.drawContours(con_contorno, [s.contorno], -1, (244, 114, 48), max(2, s.original.shape[1] // 150))
    pasos = [(s.original, "Original (reducida)"), (s.canal, "Canal usado (filtro gaussiano)"),
             (s.mascara_inicial, f"Umbral de Otsu = {s.umbral:.0f}"),
             (con_contorno, "Morfología + contorno principal"), (s.recorte, "Fruta recortada 100 × 100")]
    for columna, (dato, texto) in zip(st.columns(5), pasos):
        columna.image(dato, caption=texto, width="stretch", clamp=True)

    st.subheader("2. Características extraídas")
    color_forma = r.caracteristicas["color_forma"]
    c1, c2, c3, c4 = st.columns(4)
    c1.altair_chart(graficos.histograma(color_forma[:18], "Tono (H)", "#f28e2b"), width="stretch")
    c2.altair_chart(graficos.histograma(color_forma[18:26], "Saturación (S)", "#257de0"), width="stretch")
    c3.altair_chart(graficos.histograma(color_forma[26:34], "Valor (V)", "#6b6b6b"), width="stretch")
    c4.dataframe(pd.DataFrame({"Descriptor": NOMBRES_FORMA, "Valor": color_forma[34:].round(3)}),
                 hide_index=True, height=250, width="stretch")
    st.caption("El clasificador usa estos 46 valores: 34 de color (histogramas HSV, solo píxeles de la fruta) "
               "y 12 de forma. PCA los reduce a 20 componentes y luego KNN busca las 5 frutas más parecidas.")

    st.subheader("3. La imagen vista por PCA")
    c1, c2 = st.columns([1, 2])
    with c1:
        n = st.slider("Componentes usados en la reconstrucción", 1, apariencia.n_componentes, 10)
        pixeles = r.caracteristicas["pixeles"]
        reconstruida = apariencia.reconstruir(pixeles[None], n)[0]
        a, b = st.columns(2)
        a.image(apariencia.como_imagen(pixeles), caption="Original 32 × 32", width="stretch")
        b.image(apariencia.como_imagen(reconstruida), caption=f"Con {n} componentes", width="stretch")
        st.metric("Error de reconstrucción (50 componentes)", f"{r.error_reconstruccion:.4f}",
                  delta=f"umbral {apariencia.umbral:.4f}", delta_color="off")
        st.metric("Distancia a la fruta de entrenamiento más parecida", f"{r.distancia_vecino:.2f}",
                  delta=f"umbral {servicio().clasificador.umbral_distancia:.2f}", delta_color="off")
    with c2:
        st.markdown("**Ubicación de esta imagen (◆) en el mapa de los dos primeros componentes del clasificador**")
        st.altair_chart(graficos.mapa_pca(resultado("proyeccion_pca"), r.coordenadas_pca), width="stretch")


def pagina_pca() -> None:
    st.title("🔬 Explorar PCA")
    st.markdown("PCA busca las **direcciones en que los datos varían más** (componentes principales). Proyectar los "
                "datos sobre unas pocas de ellas conserva casi toda la información con muchos menos números.")
    if faltan_modelos():
        return
    apariencia = servicio().apariencia
    pestanas = st.tabs(["Varianza explicada", "Eigenfrutas", "Reconstrucción", "Mapa 2D"])

    with pestanas[0]:
        varianza = resultado("varianza_explicada")
        nombres = {"pixeles": "Píxeles (3.072)", "color_forma": "Color + forma (46)", "todas": "Todas (3.118)"}
        varianza["Características"] = varianza["conjunto"].map(nombres)
        grafico = alt.Chart(varianza[varianza["componente"] <= 200]).mark_line(strokeWidth=2.5).encode(
            x=alt.X("componente:Q", title="Número de componentes"),
            y=alt.Y("varianza_acumulada:Q", title="Varianza acumulada", axis=alt.Axis(format="%")),
            color="Características:N", tooltip=["Características", "componente", alt.Tooltip("varianza_acumulada", format=".1%")])
        reglas = alt.Chart(pd.DataFrame({"y": [0.8, 0.9, 0.95]})).mark_rule(strokeDash=[4, 4], color="gray").encode(y="y:Q")
        st.altair_chart((grafico + reglas).properties(height=380).interactive(), width="stretch")
        filas = []
        for conjunto, tabla in varianza.groupby("conjunto"):
            fila = {"Características": nombres[conjunto]}
            for meta in (0.8, 0.9, 0.95):
                fila[f"{int(meta * 100)} %"] = int((tabla["varianza_acumulada"] < meta).sum() + 1)
            filas.append(fila)
        st.markdown("**Componentes necesarios para explicar cada porcentaje de la varianza:**")
        st.dataframe(pd.DataFrame(filas), hide_index=True)
        st.markdown("Con las 46 características de color y forma, **16 componentes** explican el 90 % de la varianza y "
                    "**20** cerca del 97 %. Con los píxeles se necesitan 92 componentes para el 90 %, que igual es una "
                    "reducción enorme frente a 3.072 valores: hay mucha redundancia entre píxeles vecinos.")

    with pestanas[1]:
        st.markdown("Cada componente principal de los píxeles se puede mostrar como una imagen: una **eigenfruta**. "
                    "Toda fruta se aproxima como la *fruta promedio* más una combinación de eigenfrutas.")
        columnas = st.columns(6)
        columnas[0].image(apariencia.como_imagen(apariencia.pca.mean_), caption="Fruta promedio", width="stretch")
        for i, imagen in enumerate(apariencia.eigenfrutas(11)):
            varianza_i = apariencia.pca.explained_variance_ratio_[i]
            columnas[(i + 1) % 6].image(imagen, caption=f"Componente {i + 1} ({porcentaje(varianza_i)})",
                                        width="stretch")
        st.caption("Los primeros componentes capturan el tamaño y la silueta (claro/oscuro); los siguientes, el color "
                   "(rojo frente a verde o amarillo) y detalles de forma.")

    with pestanas[2]:
        ejemplos = imagenes_ejemplo()
        elegido = st.selectbox("Imagen", list(ejemplos), format_func=lambda n: NOMBRES_FRUTAS.get(n, n))
        pixeles = servicio().analizar(ejemplos[elegido]).caracteristicas["pixeles"]
        cantidades = [1, 2, 5, 10, 20, 50]
        columnas = st.columns(len(cantidades) + 1)
        columnas[0].image(apariencia.como_imagen(pixeles), caption="Original", width="stretch")
        for columna, n in zip(columnas[1:], cantidades):
            columna.image(apariencia.como_imagen(apariencia.reconstruir(pixeles[None], n)[0]),
                          caption=f"{n} componente{'s' if n > 1 else ''}", width="stretch")
        reconstruccion = resultado("reconstruccion")
        st.markdown("**Error medio de reconstrucción en el conjunto de prueba según el número de componentes:**")
        st.altair_chart(alt.Chart(reconstruccion).mark_line(point=True).encode(
            x=alt.X("n_componentes:Q", title="Número de componentes"),
            y=alt.Y("error_medio:Q", title="Error cuadrático medio"),
            tooltip=["n_componentes", alt.Tooltip("error_medio", format=".4f")]).properties(height=260),
            width="stretch")

    with pestanas[3]:
        st.markdown("Cada punto es una imagen de entrenamiento proyectada en los **dos primeros componentes** del "
                    "clasificador (de 46 valores a solo 2). Aun así, varias frutas ya forman grupos separados.")
        st.altair_chart(graficos.mapa_pca(resultado("proyeccion_pca")), width="stretch")


def pagina_metodologia() -> None:
    st.title("🛠️ Metodología")
    st.subheader("Pipeline de procesamiento")
    ruta = CARPETA_RESULTADOS / "pipeline.png"
    if ruta.exists():
        st.image(str(ruta), width="stretch")
    else:
        st.info("Ejecuta `python scripts/generar_pipeline.py` para crear el diagrama.")

    st.subheader("Técnicas utilizadas y por qué")
    st.markdown(
        "| Etapa | Técnica | Justificación |\n|---|---|---|\n"
        "| Preprocesamiento | Filtro gaussiano 5×5, reducción de tamaño | Quita ruido de la cámara y acelera el proceso con fotos grandes. |\n"
        "| Espacio de color | Conversión RGB → HSV; canal de saturación (S) | El fondo blanco y las sombras grises tienen poca saturación; la fruta, mucha. HSV separa el color de la iluminación. |\n"
        "| Segmentación | Umbral de Otsu sobre la saturación | Elige el umbral automáticamente según el histograma de cada imagen. Se comparó con Otsu en escala de grises y en un canal de *distancia al blanco*. |\n"
        "| Morfología | Apertura y cierre, contorno más grande relleno | Elimina manchas sueltas y tapa brillos o semillas dentro de la fruta. |\n"
        "| Características | Histogramas HSV (34) y descriptores de forma (12: circularidad, excentricidad, relación de aspecto, solidez, extensión y momentos de Hu) | Describen color y forma sin depender del tamaño ni de la rotación. |\n"
        "| PCA (clasificación) | Estandarización + PCA de 46 a 20 componentes | Elimina redundancia y ruido entre características; con 20 componentes KNN generaliza mejor que con las 46 originales. |\n"
        "| PCA (apariencia) | PCA de 3.072 píxeles a 50 componentes | Eigenfrutas, reconstrucción y detección de objetos desconocidos por error de reconstrucción. |\n"
        "| Clasificación | KNN con 5 vecinos (distancia euclidiana en el espacio PCA) | Fue el que mejor reconoció variedades nunca vistas, la prueba más parecida a fotos reales. Se comparó con SVM. |")

    st.subheader("Proceso de experimentación")
    registro = CARPETA_RESULTADOS / "registro_ejecucion.csv"
    if registro.exists():
        r = pd.read_csv(registro).iloc[0]
        st.info(f"🖥️ Última ejecución de `experimentos.py` (modo {r['modo']}): equipo **{r['equipo']}** "
                f"({r['sistema']}), {r['fecha']}, {r['imagenes']:,} imágenes, {r['duracion_min']} minutos. "
                f"Python {r['python']}, scikit-learn {r['scikit_learn']}.".replace(",", "."))
    st.markdown(
        "Todo se ejecutó con `experimentos.py` en el **servidor UCN**. Se usó la partición de entrenamiento y prueba "
        "de Fruits-360 y se compararon:\n"
        "1. **3 conjuntos de características** (píxeles, color + forma, todas) × **KNN y SVM** × **2 a 200 componentes** y sin PCA.\n"
        "2. **3 métodos de segmentación.**\n"
        "3. **Variedades nunca vistas:** se entrena sin una variedad completa (por ejemplo, sin las manzanas Golden) "
        "y se prueba con ella. Es la prueba más realista, porque las fotos de prueba de Fruits-360 son de las mismas "
        "frutas que las de entrenamiento.\n"
        "4. **Número de vecinos de KNN.**\n"
        "5. **Detección de anomalías** con 1.134 imágenes de objetos que no están en la lista.")

    st.subheader("Diseño de software (UML)")
    st.graphviz_chart(DIAGRAMA_UML, width="stretch")
    st.markdown(
        "**Separación de responsabilidades:** la **interfaz** (`app.py`, `graficos.py`) solo muestra datos; la "
        "**lógica de la aplicación** (`ServicioClasificacion`) carga los modelos guardados y coordina el análisis; "
        "el **procesamiento** (`SegmentadorFruta`, `ExtractorCaracteristicas`, `ProcesadorImagenes`) y los "
        "**modelos** (`ClasificadorFrutas`, `ModeloApariencia`) no dependen de Streamlit, por eso los usan tanto "
        "`experimentos.py` como la aplicación, sin duplicar código.")


DIAGRAMA_UML = """
digraph UML {
  rankdir=TB; nodesep=0.5; ranksep=0.6;
  node [shape=record, fontname="Helvetica", fontsize=10, style=filled, fillcolor="#ffffff", color="#555555"];
  edge [fontname="Helvetica", fontsize=9, color="#555555"];

  subgraph cluster_ui { label="Interfaz (Streamlit)"; style=dashed; color="#257de0"; fontcolor="#257de0";
    App [label="{app.py|+ pagina_inicio()\\l+ pagina_clasificar()\\l+ pagina_pca()\\l+ pagina_metodologia()\\l+ pagina_resultados()\\l}"];
    Graficos [label="{graficos.py|+ barras_probabilidad()\\l+ histograma()\\l+ mapa_pca()\\l+ matriz_confusion()\\l}"];
  }
  subgraph cluster_logica { label="Lógica de la aplicación"; style=dashed; color="#2a9d5c"; fontcolor="#2a9d5c";
    Servicio [label="{ServicioClasificacion|- clasificador\\l- apariencia\\l|+ analizar(imagen, metodo)\\l}"];
    Resultado [label="{«dataclass»\\nResultadoClasificacion|+ segmentacion\\l+ caracteristicas\\l+ fruta, probabilidades\\l+ error_reconstruccion\\l+ es_anomalia\\l}"];
  }
  subgraph cluster_proc { label="Procesamiento de imágenes"; style=dashed; color="#f47230"; fontcolor="#f47230";
    Procesador [label="{ProcesadorImagenes|+ procesar(imagen)\\l+ procesar_indice(indice)\\l}"];
    Segmentador [label="{SegmentadorFruta|- metodo\\l- nucleo\\l|+ segmentar(imagen)\\l- _canal()\\l- _recortar()\\l}"];
    ResSeg [label="{«dataclass»\\nResultadoSegmentacion|+ original, canal\\l+ mascara, contorno\\l+ recorte\\l}"];
    Extractor [label="{ExtractorCaracteristicas|+ pixeles()\\l+ color()\\l+ forma()\\l+ extraer()\\l}"];
  }
  subgraph cluster_modelos { label="Modelos"; style=dashed; color="#8c6d46"; fontcolor="#8c6d46";
    Guardable [label="{ModeloGuardable|+ guardar(ruta)\\l+ cargar(ruta)\\l}"];
    Clasificador [label="{ClasificadorFrutas|- modelo: Pipeline(escalado, PCA, KNN o SVM)\\l|+ entrenar(X, y)\\l+ predecir(X)\\l+ probabilidades(X)\\l+ proyectar(X)\\l}"];
    Apariencia [label="{ModeloApariencia|- pca: PCA(50)\\l- umbral\\l|+ entrenar(X)\\l+ reconstruir(X, n)\\l+ error_reconstruccion(X)\\l+ eigenfrutas()\\l}"];
  }
  Experimentos [label="{experimentos.py\\n(servidor UCN)|+ compara configuraciones\\l+ guarda modelos y resultados\\l}", fillcolor="#f4f4f4"];

  App -> Servicio [label="usa"];
  App -> Graficos [label="usa"];
  Servicio -> Resultado [label="crea"];
  Servicio -> Procesador [label="usa"];
  Servicio -> Clasificador [arrowhead=diamond, label="1"];
  Servicio -> Apariencia [arrowhead=diamond, label="1"];
  Procesador -> Segmentador [arrowhead=diamond];
  Procesador -> Extractor [arrowhead=diamond];
  Segmentador -> ResSeg [label="crea"];
  Clasificador -> Guardable [arrowhead=empty, label="hereda"];
  Apariencia -> Guardable [arrowhead=empty, label="hereda"];
  Experimentos -> Procesador [label="usa"];
  Experimentos -> Clasificador [label="entrena"];
  Experimentos -> Apariencia [label="entrena"];
}
"""


def pagina_resultados() -> None:
    st.title("📊 Resultados y discusión")
    if faltan_modelos():
        return
    pestanas = st.tabs(["Configuraciones", "Segmentación", "Variedades nuevas", "Modelo final",
                        "Anomalías", "Vecinos (k)"])

    with pestanas[0]:
        comparacion = resultado("comparacion_configuraciones")
        nombres = {"pixeles": "Píxeles (3.072)", "color_forma": "Color + forma (46)", "todas": "Todas (3.118)"}
        comparacion["Características"] = comparacion["conjunto"].map(nombres)
        comparacion["Clasificador"] = comparacion["clasificador"].str.upper()
        con_pca = comparacion[comparacion["n_componentes"] != "sin PCA"].assign(
            componentes=lambda d: d["n_componentes"].astype(int))
        sin_pca = comparacion[comparacion["n_componentes"] == "sin PCA"]
        st.markdown("**Exactitud en el conjunto de prueba según el número de componentes** "
                    "(la línea punteada es el mismo modelo **sin PCA**)")
        lineas = alt.Chart().mark_line(point=True).encode(
            x=alt.X("componentes:Q", scale=alt.Scale(type="log"), title="Número de componentes (escala log)"),
            y=alt.Y("exactitud:Q", scale=alt.Scale(domain=[0.6, 1]), axis=alt.Axis(format="%"), title="Exactitud"),
            color="Clasificador:N", tooltip=["Características", "Clasificador", "componentes",
                                             alt.Tooltip("exactitud", format=".2%")])
        referencia = alt.Chart().mark_rule(strokeDash=[5, 4]).encode(
            y="exactitud:Q", color="Clasificador:N", tooltip=["Clasificador", alt.Tooltip("exactitud", format=".2%")])
        columnas = st.columns(3)
        for columna, (conjunto, titulo) in zip(columnas, nombres.items()):
            columna.markdown(f"**{titulo}**")
            columna.altair_chart(
                (lineas.properties(data=con_pca[con_pca["conjunto"] == conjunto])
                 + referencia.properties(data=sin_pca[sin_pca["conjunto"] == conjunto])).properties(height=280),
                width="stretch")
        tabla = comparacion.sort_values("exactitud", ascending=False)[
            ["Características", "Clasificador", "n_componentes", "exactitud", "f1_macro",
             "tiempo_entrenamiento_s", "tiempo_prediccion_ms_por_imagen"]]
        st.dataframe(tabla.rename(columns={"n_componentes": "Componentes", "exactitud": "Exactitud",
                                           "f1_macro": "F1 macro", "tiempo_entrenamiento_s": "Entrenamiento (s)",
                                           "tiempo_prediccion_ms_por_imagen": "Predicción (ms/imagen)"}),
                     hide_index=True, height=300, width="stretch",
                     column_config={"Exactitud": st.column_config.NumberColumn(format="%.4f"),
                                    "F1 macro": st.column_config.NumberColumn(format="%.4f"),
                                    "Entrenamiento (s)": st.column_config.NumberColumn(format="%.2f"),
                                    "Predicción (ms/imagen)": st.column_config.NumberColumn(format="%.3f")})
        st.markdown(TEXTO_CONFIGURACIONES)

    with pestanas[1]:
        segmentacion = resultado("comparacion_segmentacion")
        segmentacion["Método"] = segmentacion["metodo_segmentacion"].map(NOMBRES_METODOS)
        largo = segmentacion.melt(id_vars="Método", value_vars=["exactitud", "exactitud_variedades_nuevas"],
                                  var_name="Evaluación", value_name="Exactitud")
        largo["Evaluación"] = largo["Evaluación"].map({"exactitud": "Conjunto de prueba",
                                                       "exactitud_variedades_nuevas": "Variedades nunca vistas"})
        st.altair_chart(alt.Chart(largo).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("Exactitud:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
            y=alt.Y("Método:N", title=None), color=alt.Color("Evaluación:N", title=None), yOffset="Evaluación:N",
            tooltip=["Método", "Evaluación", alt.Tooltip("Exactitud", format=".1%")]
        ).properties(height=220), width="stretch")
        st.markdown("**Máscaras obtenidas por cada método en frutas difíciles:**")
        ejemplos = imagenes_ejemplo()
        for fruta in ["limon", "palta", "frutilla"]:
            columnas = st.columns(4)
            columnas[0].image(ejemplos[fruta], caption=NOMBRES_FRUTAS[fruta], width="stretch")
            for columna, metodo in zip(columnas[1:], NOMBRES_METODOS):
                columna.image(SegmentadorFruta(metodo).segmentar(ejemplos[fruta]).mascara,
                              caption=NOMBRES_METODOS[metodo], width="stretch")
        st.markdown(TEXTO_SEGMENTACION)

    with pestanas[2]:
        comparacion = resultado("comparacion_variedades_nuevas")
        comparacion["Configuración"] = comparacion.apply(
            lambda f: f"{f['clasificador'].upper()} · {f['conjunto'].replace('_', ' + ')} · "
                      f"{'sin PCA' if f['n_componentes'] == 'sin PCA' else str(f['n_componentes']) + ' comp.'}", axis=1)
        st.markdown("**Exactitud promedio al reconocer una variedad que el modelo nunca vio**")
        st.altair_chart(alt.Chart(comparacion).mark_bar(cornerRadiusEnd=4).encode(
            x=alt.X("exactitud_variedades_nuevas:Q", axis=alt.Axis(format="%"), title="Exactitud promedio",
                    scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("Configuración:N", sort="-x", title=None),
            color=alt.Color("clasificador:N", title="Clasificador"),
            tooltip=["Configuración", alt.Tooltip("exactitud_variedades_nuevas", format=".1%")]
        ).properties(height=330), width="stretch")
        variedades = resultado("variedades_nuevas")
        variedades["Fruta"] = variedades["fruta"].map(NOMBRES_FRUTAS)
        st.markdown("**Detalle por variedad (configuración final, con y sin PCA)**")
        st.altair_chart(alt.Chart(variedades).mark_bar().encode(
            x=alt.X("exactitud:Q", axis=alt.Axis(format="%"), title="Exactitud con la variedad nunca vista"),
            y=alt.Y("variedad_excluida:N", title=None, sort=None), color=alt.Color("pca:N", title=None),
            yOffset="pca:N", tooltip=["Fruta", "variedad_excluida", "pca", alt.Tooltip("exactitud", format=".1%")]
        ).properties(height=520), width="stretch")
        st.markdown(TEXTO_VARIEDADES)

    with pestanas[3]:
        metricas = resultado("metricas_por_fruta")
        matriz = pd.read_csv(CARPETA_RESULTADOS / "matriz_confusion.csv", index_col=0)
        total, aciertos = matriz.values.sum(), np.trace(matriz.values)
        c1, c2, c3 = st.columns(3)
        c1.metric("Exactitud en prueba", porcentaje(aciertos / total, 2))
        c2.metric("Imágenes de prueba", f"{total:,}".replace(",", "."))
        c3.metric("Errores", int(total - aciertos))
        col1, col2 = st.columns([3, 2])
        col1.altair_chart(graficos.matriz_confusion(matriz), width="stretch")
        metricas["Fruta"] = metricas["fruta"].map(NOMBRES_FRUTAS)
        col2.dataframe(metricas[["Fruta", "imagenes", "precision", "exhaustividad"]].rename(
            columns={"imagenes": "Imágenes", "precision": "Precisión", "exhaustividad": "Exhaustividad"}),
            hide_index=True, width="stretch",
            column_config={"Precisión": st.column_config.NumberColumn(format="%.3f"),
                           "Exhaustividad": st.column_config.NumberColumn(format="%.3f")})
        st.markdown(f"Configuración final: **KNN con {CONFIGURACION_FINAL['n_vecinos']} vecinos**, características de "
                    f"**color y forma**, **PCA de 46 a {CONFIGURACION_FINAL['n_componentes']} componentes** y "
                    f"segmentación con **{NOMBRES_METODOS[CONFIGURACION_FINAL['metodo_segmentacion']]}**.")

    with pestanas[4]:
        anomalias = resultado("anomalias")
        resumen = resultado("anomalias_resumen").iloc[0]
        criterios = resultado("anomalias_criterios")
        st.dataframe(criterios.rename(columns={"criterio": "Criterio", "falsas_alarmas": "Falsas alarmas (frutas conocidas)",
                                               "desconocidos_detectados": "Objetos desconocidos detectados"}),
                     hide_index=True, width="stretch",
                     column_config={c: st.column_config.ProgressColumn(c, format="percent", min_value=0, max_value=1)
                                    for c in ["Falsas alarmas (frutas conocidas)", "Objetos desconocidos detectados"]})
        st.markdown(f"AUC (capacidad de separar frutas de objetos desconocidos, 1 = perfecta): error de reconstrucción "
                    f"**{resumen['auc_pca']:.3f}**, distancia en el espacio PCA **{resumen['auc_distancia']:.3f}**.")
        limite = float(anomalias["error_reconstruccion"].quantile(0.995))
        st.markdown("**Error de reconstrucción de PCA: frutas conocidas frente a objetos desconocidos** "
                    "(línea punteada = umbral)")
        st.altair_chart(alt.Chart(anomalias[anomalias["error_reconstruccion"] <= limite]).mark_bar(opacity=0.6).encode(
            x=alt.X("error_reconstruccion:Q", bin=alt.Bin(maxbins=70), title="Error de reconstrucción"),
            y=alt.Y("count():Q", stack=None, title="Imágenes"), color=alt.Color("tipo:N", title=None)
        ).properties(height=300) + alt.Chart(pd.DataFrame({"x": [resumen["umbral"]]})).mark_rule(
            color="black", strokeDash=[5, 4], size=2).encode(x="x:Q"), width="stretch")
        st.markdown(TEXTO_ANOMALIAS)

    with pestanas[5]:
        vecinos = resultado("vecinos")
        largo = vecinos.melt(id_vars="n_vecinos", value_vars=["exactitud", "exactitud_variedades_nuevas"],
                             var_name="Evaluación", value_name="Exactitud")
        largo["Evaluación"] = largo["Evaluación"].map({"exactitud": "Conjunto de prueba",
                                                       "exactitud_variedades_nuevas": "Variedades nunca vistas"})
        st.altair_chart(alt.Chart(largo).mark_line(point=True).encode(
            x=alt.X("n_vecinos:O", title="Número de vecinos (k)"),
            y=alt.Y("Exactitud:Q", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0.4, 1])),
            color=alt.Color("Evaluación:N", title=None), tooltip=["n_vecinos", "Evaluación", alt.Tooltip("Exactitud", format=".1%")]
        ).properties(height=300), width="stretch")
        st.markdown(TEXTO_VECINOS)


TEXTO_CONFIGURACIONES = """
**Análisis**

- **El conjunto de características importa más que el clasificador.** Con *color + forma* (46 valores) casi todas
  las configuraciones superan el 99 %; con *píxeles* (3.072 valores) el máximo es 98,5 %, y KNN no pasa del 94 %.
  Los histogramas de color y los descriptores de forma ya resumen lo que distingue a cada fruta; los píxeles, en
  cambio, cambian mucho cuando la fruta gira.
- **Muy pocos componentes pierden información:** con 2 componentes la exactitud cae a 64–70 %. Desde unos 10–20
  componentes los resultados se estabilizan.
- **PCA aporta velocidad y quita ruido.** Con píxeles, el SVM sin PCA tarda **128 s** en entrenar y logra 97,8 %;
  con PCA de 50 componentes tarda **2,8 s** (45 veces menos) y logra **98,5 %**. Con *color + forma*, KNN con 20
  componentes logra 99,75 %, más que sin PCA (99,69 %).
- **Por qué no se eligió simplemente el 100 %:** el conjunto de prueba de Fruits-360 tiene fotos de **las mismas
  frutas** que el de entrenamiento (solo rotadas), así que es una prueba fácil. La decisión final se tomó con la
  prueba de **variedades nunca vistas** (siguiente pestaña), donde KNN fue claramente mejor que SVM.
"""
TEXTO_SEGMENTACION = """
**Análisis**

- Con el conjunto de prueba los tres métodos superan el 98,8 %, pero con **variedades nunca vistas** la
  **saturación** es claramente mejor (**72,8 %** frente a 66,5 % y 62,8 %).
- La **saturación** separa bien el fondo blanco y las **sombras grises** (que tienen poca saturación), algo
  importante con fotos reales. Su punto débil son las zonas sin color, como el centro blanco de algunas frutillas o
  el brillo de la palta negra (se ve en las máscaras de arriba).
- La **escala de grises** falla con frutas claras, como el limón, que se confunde con el fondo.
- Por eso el método final es **Otsu sobre la saturación**, seguido de apertura, cierre y relleno del contorno principal,
  que tapan los huecos que deja la umbralización.
"""
TEXTO_VARIEDADES = """
**Análisis**

- Esta es la prueba **más exigente y más realista**: el modelo nunca vio, por ejemplo, una manzana Golden
  (amarilla), y tiene que reconocerla igual. Se parece a lo que pasa con una foto tomada en casa.
- **KNN con PCA de 20 componentes fue la mejor configuración (72,8 %)**, por sobre KNN sin PCA (70,1 %) y todos los
  SVM (máximo 66,2 %). El SVM aprende fronteras muy ajustadas a las variedades que conoce; KNN, en cambio, compara
  con los ejemplos más parecidos, lo que funciona mejor ante algo nuevo.
- **PCA ayuda a generalizar:** con 20 componentes la palta verde (*Avocado 1*) se reconoce en un 70 % de los casos,
  frente a 31 % sin PCA. Al quedarse con las direcciones de mayor variación, PCA descarta detalles que son propios de
  cada variedad.
- **Casos difíciles:** la manzana Golden (18 %) es amarilla como el limón y la pera; la palta *Avocado 2* (0 %) tiene
  una textura gris muy distinta de las demás paltas; la frutilla *Strawberry 1* (0 %) es más alargada y oscura. Si
  una variedad es muy distinta de todo lo que el modelo conoce, no la puede reconocer: **los datos de entrenamiento
  deben incluir la variedad de frutas que se quiere reconocer**.
"""
TEXTO_ANOMALIAS = """
**Análisis**

- El **error de reconstrucción** de la PCA de píxeles detecta pocos objetos desconocidos (8,7 %): la coliflor, la
  cebolla o la nuez son objetos redondeados sobre fondo blanco, y las eigenfrutas los reconstruyen bastante bien.
- La **distancia al vecino más cercano en el espacio PCA** del clasificador funciona mucho mejor (**83,5 %** de los
  objetos desconocidos detectados con solo 4,0 % de falsas alarmas; AUC 0,978): un objeto que no es una de las 8
  frutas queda lejos de todas ellas en los 20 componentes de color y forma.
- El **criterio final** marca una imagen como desconocida si se cumple **cualquiera de los dos**: detecta el
  **83,7 %** de los objetos desconocidos, con **6,1 %** de falsas alarmas. Ambos umbrales son el percentil 99 de las
  frutas de entrenamiento.
- Por objeto: jengibre y nuez 100 %, coliflor 97 %, berenjena 96 % y cebolla 85 %. **El choclo solo se detecta en un
  11 %**: es amarillo y alargado como el plátano, así que en color y forma queda muy cerca de él. Para distinguirlos
  harían falta características de **textura** (los granos del choclo).
"""
TEXTO_VECINOS = """
**Análisis**

- Con **k = 1** el conjunto de prueba llega al 100 %, porque cada foto de prueba tiene una "gemela" rotada en el
  entrenamiento, pero baja con variedades nuevas (71,8 %).
- **k = 5** logra el mejor resultado con variedades nuevas (**72,8 %**) y mantiene 99,75 % en prueba: votar entre 5
  vecinos hace al modelo menos sensible a un ejemplo aislado. Valores mayores no mejoran.
"""


def pagina_conclusiones() -> None:
    st.title("✅ Conclusiones")
    st.markdown(TEXTO_CONCLUSIONES)
    st.subheader("Referencias")
    st.markdown(
        "- Mureșan, H. y Oltean, M. (2018). *Fruit recognition from images using deep learning*. Acta Universitatis "
        "Sapientiae, Informatica, 10(1), 26–42. Conjunto de datos Fruits-360: https://github.com/fruits-360\n"
        "- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, "
        "Man, and Cybernetics*, 9(1), 62–66.\n"
        "- Hu, M.-K. (1962). Visual pattern recognition by moment invariants. *IRE Transactions on Information Theory*, 8(2), 179–187.\n"
        "- Turk, M. y Pentland, A. (1991). Eigenfaces for recognition. *Journal of Cognitive Neuroscience*, 3(1), 71–86.\n"
        "- Jolliffe, I. T. (2002). *Principal Component Analysis* (2.ª ed.). Springer.\n"
        "- Bibliotecas: NumPy, Pandas, OpenCV, scikit-learn, Altair y Streamlit (documentación oficial).")


TEXTO_CONCLUSIONES = """
### Principales conclusiones

1. **Se cumplió el objetivo general:** la aplicación reconoce 8 frutas en una fotografía con **99,75 % de exactitud**
   en el conjunto de prueba (8 errores en 3.246 imágenes, todos en peras) y **72,8 %** con variedades que nunca vio.
2. **La visión por computador es la base de la solución.** Separar la fruta del fondo (Otsu sobre la saturación y
   morfología) permite medir el color y la forma **solo de la fruta**. Con esas 46 características los resultados son
   mejores y mucho más rápidos que con los 3.072 píxeles.
3. **PCA cumplió tres roles:**
   - **reducir dimensión:** de 46 a 20 componentes (97 % de la varianza), con mejor generalización (72,8 % contra
     70,1 % sin PCA); con píxeles, entrenar fue 45 veces más rápido y más exacto;
   - **representar y visualizar:** eigenfrutas, reconstrucciones y el mapa 2D de las frutas;
   - **detectar objetos desconocidos:** la distancia en el espacio PCA detecta el 84 % de los objetos que no son
     frutas de la lista.
4. **La experimentación cambió las decisiones.** Con el conjunto de prueba "fácil" el SVM parecía mejor (100 %);
   la prueba con variedades nuevas mostró que KNN generaliza mejor. También cambió el método de segmentación.

### Cumplimiento de los objetivos

| Objetivo | Resultado |
|---|---|
| Segmentar la fruta y extraer color y forma | ✅ Otsu en saturación + morfología + contorno; 34 valores de color y 12 de forma |
| Reducir la dimensión con PCA | ✅ 46 → 20 componentes (97 % de la varianza); 3.072 → 50 en la PCA de apariencia |
| Comparar clasificadores con y sin PCA | ✅ KNN y SVM, de 2 a 200 componentes y sin PCA, con dos tipos de evaluación |
| Detectar imágenes que no son frutas | ✅ 83,7 % detectadas, 6,1 % de falsas alarmas |
| Construir la aplicación | ✅ Esta aplicación, con uso interactivo y documentación del trabajo |

### Limitaciones

- **Fondo claro y una sola fruta por foto:** la segmentación supone un fondo blanco o claro y elige el objeto más grande.
- **Fotos de laboratorio:** Fruits-360 tiene fotos con iluminación controlada; con fotos caseras (sombras, otra cámara)
  el desempeño baja, como muestra la prueba con variedades nuevas.
- **Variedades no representadas:** el modelo no reconoce bien una variedad muy distinta de las que conoce
  (por ejemplo, una manzana amarilla).
- **El conjunto de prueba es optimista:** sus fotos son de las mismas frutas del entrenamiento.

### Posibles mejoras

- Agregar fotos propias y más variedades de cada fruta al entrenamiento.
- Usar descriptores de textura (LBP o GLCM) para distinguir mejor la piel de la palta, el kiwi o la pera.
- Segmentar varias frutas en una misma foto (todos los contornos, no solo el más grande).
- Probar redes neuronales convolucionales, que aprenden las características directamente de las imágenes.
"""

PAGINAS = {"🏠 Inicio": pagina_inicio, "🔍 Clasificar una fruta": pagina_clasificar, "🔬 Explorar PCA": pagina_pca,
           "🛠️ Metodología": pagina_metodologia, "📊 Resultados": pagina_resultados,
           "✅ Conclusiones": pagina_conclusiones}

with st.sidebar:
    st.markdown("## 🍎 Clasificador de frutas")
    pagina = st.radio("Secciones", list(PAGINAS), label_visibility="collapsed")
    st.divider()
    st.caption("Visión por computador + PCA · Programación Científica 2026")
PAGINAS[pagina]()
