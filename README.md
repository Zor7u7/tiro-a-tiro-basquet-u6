# Tiro a tiro: ¿el taller de tiro mete más canastas?

Práctica final (Unidad 6) · Análisis y Exploración de Datos (INC-2505).
TecNM, Instituto Tecnológico de Cuautla · Ingeniería en Sistemas Computacionales, 7.º semestre.

Tablero en Streamlit sobre la liga intramuros de basquetbol del Tec: con el registro tiro a tiro
de la temporada y la encuesta de cierre, decide si conviene volver obligatorio el taller de tiro
de los sábados o dirigir sus lugares a ciertos perfiles de tirador.

| Página | Unidad | Qué hay |
|---|---|---|
| Marcador | U6 | KPI, mapa de tiros en media cancha FIBA, puntos por tiro por zona, veredicto |
| La duela | U1 | Situación, pregunta de decisión, diccionario, perfil de calidad (SQL) y protocolo ético |
| Exploración | U2 | Media, mediana, desviación y rango; histograma, caja, regla de Tukey; subgrupos |
| Limpieza | U3 | Duplicados, imputación por mediana, winsorización/capping, z-score, min-max; antes y después |
| Inferencia | U4 | Prueba t de Welch con IC 95 %, sesgo de selección por perfil, regresión y Pearson |
| Perfiles | U5 | K-means con k elegido por silueta; perfiles nombrados con una acción cada uno |
| Decisión | U6 | Historia de datos y recomendación en cinco pasos |

## Archivos

| Archivo | Contenido |
|---|---|
| `app.py` | Interfaz de Streamlit (7 páginas con `st.navigation`, filtros persistentes) |
| `analisis.py` | Motor analítico con DuckDB, SciPy y scikit-learn. Ejecutable: `python analisis.py` |
| `graficas.py` | Gráficas interactivas con Plotly (incluye la media cancha) |
| `generar_datos.py` | Genera los datos simulados con semilla fija |
| `exportar_figuras.py` | Figuras estáticas para el informe |
| `datos/jugadores_temporada.csv` | 429 registros crudos de jugadores (con problemas de calidad diseñados) |
| `datos/tiros_campo.csv` | 18,528 tiros de campo con coordenadas |

## Ejecución local

```bash
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
python analisis.py              # resultados en consola
streamlit run app.py            # http://localhost:8501
```
