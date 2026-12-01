
# Contrato del modelo (para batch y API: R7, R8)

- **Registry**: `bank-attrition-churn`; cargar siempre por alias: `models:/bank-attrition-churn@champion`.
- **Tipo**: pyfunc custom; el preprocesamiento (imputación, escalado, one-hot) viaja dentro del modelo.
- **Entrada**: DataFrame con **una fila por cliente y corte** y las columnas de la signature (`python -m bank_attrition.registry contract`).
  Las features de requerimientos las calcula `bank_attrition.features.build_features(clientes, requerimientos, spec, cfg)`
  con `spec = contract["metadata"]["feature_spec"]` (se guarda con el modelo). Batch y API deben usar esa misma función.
  `ID_CORRELATIVO` y `CODMES` son metadatos: no entran al modelo.
- **Salida**: DataFrame con la columna `probabilidad_fuga` (float en [0, 1]).
- **Decil/segmento**: `bank_attrition.metrics.assign_decile(score)` (1 = menor riesgo, 10 = mayor).
- **Versión**: `mlflow.MlflowClient().get_model_version_by_alias(name, "champion").version` para reportarla en cada salida.
- **Errores**: columnas faltantes o con tipo inválido hacen fallar `predict` con un mensaje de esquema; la API valida antes y responde HTTP 422.

```python
import os
import mlflow

mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
model = mlflow.pyfunc.load_model("models:/bank-attrition-churn@champion")
scores = model.predict(features_df)["probabilidad_fuga"]
```

El entorno del modelo (`requirements.txt`/`conda.yaml`) se guarda junto al artefacto; instalar `mlflow==3.18.0` en batch/API.

## Implementación de referencia (batch R7)

`bank_attrition.score` aplica este contrato de punta a punta y es el núcleo del batch de R7:

- `resolve_model`: resuelve el alias de MLflow a una versión, recupera `feature_spec` y las columnas de entrada.
- `build_model_input`: verifica las columnas requeridas y falla con `ValueError` cuando falta alguna.
- `score_table`: genera probabilidades, deciles y segmentos de riesgo, ordenando los resultados.

El procesamiento utiliza las mismas definiciones de variables y transformaciones almacenadas con el modelo registrado.

## Implementación online (R8)

El endpoint `equipo1-bank-attrition-online` se encuentra desplegado en **Amazon SageMaker Serverless**, utilizando el modelo `bank-attrition-churn` mediante el alias `champion`.

- **Entrada:** solicitud JSON con las variables requeridas por el modelo.
- **Salida:** probabilidad de fuga y versión del modelo utilizado.
- **Validación:** HTTP 200 para solicitudes válidas y HTTP 422 para entradas incorrectas.
- **Consistencia:** utiliza el contrato y preprocesamiento del modelo registrado en MLflow, manteniendo compatibilidad con R7.
- **Despliegue:** automatizado y versionado mediante GitHub Actions (`cd.yml`).

La inferencia online fue validada mediante pruebas funcionales y de manejo de errores.

Para ejemplos de solicitudes y respuestas, consultar [`examples/`](../examples/). Las evidencias se encuentran en [evidencias.md](evidencias.md).
