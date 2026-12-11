# Retención de clientes: predicción de bajas (A3, K. Proyecto final)

Autor: Javier Pontón González (usuario de Kaggle `javoponton`, equipo «Javier Pontón González»).

Código del proyecto final de la asignatura A3 (Ciencia de datos y aprendizaje automático) del Máster en Investigación en IA (UIMP). La competición de Kaggle es `retencion-de-clientes-para-una-entidad-financiera`: predecir qué clientes de un banco se dan de baja (`Exited`), con la F1 de la clase positiva como métrica. El modelo elegido es un LightGBM con valores faltantes nativos y umbral de F1 ajustado por validación cruzada interna (F1 en CV 5x3 de 0,6030; F1 pública en Kaggle de 0,61302).

## Contenido

- `code/common.py`: carga de datos, transformador `ChurnFeatures`, particiones y evaluación.
- `code/mdlp.py` y `code/test_mdlp.py`: discretización MDLP propia y su prueba (ejemplo de 14 valores, corte en 7,5).
- `code/01_eda.py` a `code/09_mdlp_cuts.py`: un script por fase (exploración, modelos, preprocesado, selección de variables, ajuste, modelo final, pruebas estadísticas, cortes de MDLP).
- `code/11_threshold_grid.py`: F1 fuera de pliegue del modelo final con cada umbral fijo entre 0,20 y 0,50.
- `out/`: tablas y registros de cada ejecución (resúmenes `*_summary.md`, resultados por partición `*_folds.csv`, `stats_pairs.md`, parámetros elegidos).
- `out/submissions_kaggle.txt` y `out/leaderboard_kaggle.txt`: puntuaciones públicas copiadas de Kaggle con su CLI (sin datos de clientes).
- `figs/`: figuras 1 a 5 de la memoria.

## Datos

Los datos de la competición no están en este repositorio, porque las normas de Kaggle no permiten redistribuirlos. Tampoco se incluyen los ficheros de envío ni las predicciones fuera de pliegue, que contienen identificadores y etiquetas del conjunto de entrenamiento. Para reproducir hay que aceptar las normas de la competición con una cuenta de Kaggle y descargar los datos en `data/`:

```bash
kaggle competitions download -c retencion-de-clientes-para-una-entidad-financiera -p data
unzip data/*.zip -d data
```

Debe quedar `data/train.csv`, `data/test.csv` y `data/sample_submission.csv`.

## Reproducir

Python 3.12. Todas las semillas están fijadas (42).

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt
mkdir -p out figs
cd code
../.venv/bin/python 01_eda.py
../.venv/bin/python test_mdlp.py
../.venv/bin/python 02_models.py
../.venv/bin/python 03_preproc.py
../.venv/bin/python 04_selection.py
../.venv/bin/python 04_selection.py importance
../.venv/bin/python 05_tuning.py
../.venv/bin/python 07_stats.py
../.venv/bin/python 09_mdlp_cuts.py
../.venv/bin/python 06_final.py lgbm_default
../.venv/bin/python 11_threshold_grid.py lgbm_default
```

`06_final.py lgbm_default` genera `out/submission_final.csv`, el fichero que se envió a Kaggle. Todo junto tarda unos 25 minutos en una máquina con 4 hilos. Los parámetros de la búsqueda aleatoria de la ejecución original están en `out/lgbm_best_params.json`.

`out/final_lgbm_tuned.json` usa los hiperparámetros buscados con todo el entrenamiento, así que su F1 fuera de pliegue (0,6036) es optimista; la memoria usa la estimación de la CV anidada (0,6031, `out/tuning_summary.md`).
