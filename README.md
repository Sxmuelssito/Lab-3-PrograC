# Clasificador de frutas: visión por computador y PCA

Laboratorio 3 de Programación Científica. Aplicación que reconoce 8 frutas (manzana, plátano, naranja, limón,
pera, kiwi, frutilla y palta) en una fotografía, usando segmentación con OpenCV, características de color y
forma, PCA y un clasificador SVM. La aplicación de Streamlit cumple el rol de informe.

## Instalación

```bash
pip install -r requirements.txt
```

También se necesita `git` para descargar los datos.

## Ejecución

Los pasos 1 y 2 se ejecutan en el **servidor UCN**; el paso 4 en el computador personal.

```bash
# 1. Descargar el subconjunto de Fruits-360 (≈100 MB, crea datos/indice_imagenes.csv)
python scripts/descargar_datos.py

# 2. Experimentos: compara alternativas y guarda el modelo final (≈15 minutos)
python experimentos.py

# 3. Generar el diagrama del pipeline (resultados/pipeline.png)
python scripts/generar_pipeline.py

# 4. Abrir la aplicación
streamlit run app.py
```

Los modelos entrenados (`modelos/`) y los resultados (`resultados/`) quedan guardados, así que la aplicación
no vuelve a entrenar. Para abrir la aplicación en otro computador basta con copiar esas dos carpetas junto con
el código y `imagenes_ejemplo/`.

## Estructura

```
app.py                      Aplicación Streamlit (interfaz)
experimentos.py             Experimentación y entrenamiento del modelo final
scripts/descargar_datos.py  Descarga de datos
scripts/generar_pipeline.py Diagrama del pipeline
src/config.py               Rutas, frutas y parámetros
src/segmentacion.py         SegmentadorFruta: filtro, umbral de Otsu, morfología, contorno y recorte
src/caracteristicas.py      ExtractorCaracteristicas: píxeles, histogramas HSV y descriptores de forma
src/procesador.py           ProcesadorImagenes: segmentación + características
src/modelo.py               ClasificadorFrutas (escalado + PCA + SVM/KNN) y ModeloApariencia (PCA de píxeles)
src/servicio.py             ServicioClasificacion: lógica de la aplicación
src/graficos.py             Gráficos de la aplicación
```

## Datos

Fruits-360 (Mureșan y Oltean, 2018), https://github.com/fruits-360
