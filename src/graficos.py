"""Gráficos reutilizables de la aplicación (Altair, incluido con Streamlit)."""

import altair as alt
import pandas as pd

from src.config import NOMBRES_FRUTAS

COLORES_FRUTAS = {"Manzana": "#d62728", "Plátano": "#e8c62e", "Naranja": "#f28e2b", "Limón": "#b5bd2d",
                  "Pera": "#8cb369", "Kiwi": "#8c6d46", "Frutilla": "#e377c2", "Palta": "#2a6f3e"}
ESCALA_FRUTAS = alt.Scale(domain=list(COLORES_FRUTAS), range=list(COLORES_FRUTAS.values()))


def nombre(fruta: str) -> str:
    return NOMBRES_FRUTAS.get(fruta, fruta)


def barras_probabilidad(probabilidades: dict[str, float]) -> alt.Chart:
    datos = pd.DataFrame({"Fruta": [nombre(f) for f in probabilidades], "Probabilidad": list(probabilidades.values())})
    return alt.Chart(datos).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("Probabilidad:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("Fruta:N", sort="-x", title=None),
        color=alt.Color("Fruta:N", scale=ESCALA_FRUTAS, legend=None),
        tooltip=["Fruta", alt.Tooltip("Probabilidad:Q", format=".1%")],
    ).properties(height=240)


def histograma(valores, titulo: str, color: str) -> alt.Chart:
    datos = pd.DataFrame({"Intervalo": range(1, len(valores) + 1), "Proporción": valores})
    return alt.Chart(datos).mark_bar(color=color).encode(
        x=alt.X("Intervalo:O", title=titulo), y=alt.Y("Proporción:Q", axis=alt.Axis(format="%")),
        tooltip=["Intervalo", alt.Tooltip("Proporción:Q", format=".1%")],
    ).properties(height=170)


def mapa_pca(proyeccion: pd.DataFrame, punto=None) -> alt.Chart:
    datos = proyeccion.assign(Fruta=proyeccion["fruta"].map(nombre))
    puntos = alt.Chart(datos).mark_circle(size=18, opacity=0.6).encode(
        x=alt.X("pc1:Q", title="Componente principal 1"), y=alt.Y("pc2:Q", title="Componente principal 2"),
        color=alt.Color("Fruta:N", scale=ESCALA_FRUTAS), tooltip=["Fruta"],
    )
    if punto is None:
        return puntos.properties(height=430).interactive()
    marca = alt.Chart(pd.DataFrame({"pc1": [punto[0]], "pc2": [punto[1]]})).mark_point(
        shape="diamond", size=420, filled=True, color="black", stroke="white", strokeWidth=2).encode(x="pc1:Q", y="pc2:Q")
    return (puntos + marca).properties(height=430).interactive()


def matriz_confusion(matriz: pd.DataFrame) -> alt.Chart:
    datos = matriz.rename(index=nombre, columns=nombre).reset_index(names="Real") \
        .melt(id_vars="Real", var_name="Predicha", value_name="Imágenes")
    base = alt.Chart(datos).encode(x=alt.X("Predicha:N", sort=None), y=alt.Y("Real:N", sort=None))
    celdas = base.mark_rect().encode(color=alt.Color("Imágenes:Q", scale=alt.Scale(scheme="blues", type="symlog")),
                                     tooltip=["Real", "Predicha", "Imágenes"])
    texto = base.mark_text(fontSize=12).encode(
        text="Imágenes:Q", color=alt.condition("datum['Imágenes'] > 100", alt.value("white"), alt.value("black")))
    return (celdas + texto).properties(height=380)
