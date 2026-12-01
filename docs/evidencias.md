
# Evidencias

Enlaces verificables por requerimiento. Las fechas están en UTC. El servidor MLflow es `http://50.16.69.79:5000` (usuario y contraseña en SSM).

## R6 · CI/CD

| Evidencia | Enlace / identificador |
|---|---|
| Entrenamiento automatizado (`train.yml`): tests → train (OIDC, S3, MLflow remoto, Registry) → smoke-score | [run 45338045572](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-equipo-1/actions/runs/45338045572), que registró la v2 como `challenger` |
| CD batch (`cd.yml`): tests → imagen en ECR → Model + Pipeline + schedule → ejecución completa del pipeline | [run 45407955766](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-equipo-1/actions/runs/45407955766) (24/11/2026, lanzado manualmente desde `feature/batch-transform`) |
| **CD final desde `master` (R6/R7/R8)**: tests → imagen Docker en ECR → despliegue batch y online → pruebas posteriores | **[run 46728915478](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-equipo-1/actions/runs/46728915478)** — ejecución exitosa con los cinco jobs aprobados |

### Validación final del CD

Tras la integración a `master`, el workflow `cd.yml` completó exitosamente los cinco jobs.

| Job | Resultado |
|---|---|
| Lint y pruebas | Success |
| Imagen en ECR | Success |
| Desplegar batch (SageMaker Pipeline + Scheduler) | Success |
| Prueba posterior batch | Success |
| R8 - Desplegar y probar endpoint online | Success |

La ejecución confirma la integración automatizada de R7 y R8, incluyendo la publicación de la imagen Docker, el despliegue batch y la actualización del endpoint online mediante GitHub Actions.

## R7 · Inferencia batch en AWS (SageMaker Batch Transform)

**Ejecución manual** (la prueba posterior del CD), `i7b7vqvjti2u`, del 24/11/2026: **Succeeded**.

| Paso | Job | Resultado |
|---|---|---|
| PrepararFeatures (Processing) | `pipelines-i7b7vqvjti2u-PrepararFeatures-wafJlYnxVa` | 14.000 clientes → `batch/202408/i7b7vqvjti2u/input/registros.jsonl` y `manifest.json` (champion **v1**) |
| ScorearTransform (Batch Transform) | `pipelines-i7b7vqvjti2u-ScorearTransform-RltlXfD9Oe` | `batch/202408/i7b7vqvjti2u/output/registros.jsonl.out` |
| PublicarScoresDrift (Processing) | `pipelines-i7b7vqvjti2u-PublicarScoresDrift-nc7J2pKof1` | `scores/202408/scores_202408_20261124_v1.csv` y `monitoring/202408/drift_202408_20261124_v1.{csv,json}` |

- **MLflow**: run `batch-202408-20261124` (`78b3b8f4555c4293ab0e492a07dda422`, tag `stage=batch_inference`).
  - 14.000 clientes; score medio 0,157, p90 0,445.
  - Segmentos Alto/Medio/Bajo: 20 % / 30 % / 50 %.
- **Logs**: CloudWatch `/aws/sagemaker/ProcessingJobs` y `/aws/sagemaker/TransformJobs`, con streams `pipelines-i7b7vqvjti2u-*`.

**Ejecución automática** con EventBridge Scheduler: `489clq7fmntx`, del 24/11/2026, **Succeeded**.

- La disparó el schedule de una sola vez `equipo1-batch-mensual-evidencia-202611241413`, a las 14:13 UTC.
- Duró de 14:13:08 a 14:21:38 UTC, unos 8,5 minutos.
- SageMaker registra como creador a `assumed-role/equipo1-scheduler-batch-role`: **la inició el Scheduler, no una persona ni el CD**.
- Los tres pasos terminaron en `Succeeded`: `pipelines-489clq7fmntx-PrepararFeatures-zgGFUzxSeG`,
  `pipelines-489clq7fmntx-ScorearTransform-alyFRLkM6O` y `pipelines-489clq7fmntx-PublicarScoresDrift-kOANrylXVt`.
- Escribió el mismo CSV del día (`scores_202408_20261124_v1.csv`). El bucket tiene versionado, así que las dos
  ejecuciones quedan como versiones distintas del objeto. Los intermedios de cada una viven en su propio prefijo
  `batch/202408/<ejecución>/`.
- La programación recurrente es el schedule `equipo1-batch-mensual`: `cron(0 6 1 * ? *)`, America/Lima, estado
  `ENABLED`.

## R8 · Validación de inferencia online y latencia

### 1. Despliegue del endpoint

Se implementó un endpoint de inferencia online mediante Amazon SageMaker Serverless, denominado `equipo1-bank-attrition-online`.

El endpoint utiliza el modelo `bank-attrition-churn`, registrado en MLflow, con el alias `champion` y la versión `1`.

**Estado del endpoint:** `InService`.

El despliegue automatizado fue validado mediante el [run 46728915478](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-equipo-1/actions/runs/46728915478), que completó correctamente el job de creación o actualización y prueba del endpoint online.

### 2. Validación funcional

Se realizaron pruebas reales de inferencia utilizando Boto3 y solicitudes en formato JSON.

| Prueba | Resultado esperado | Resultado obtenido | Estado |
|---|---|---|---|
| JSON válido | HTTP 200 y predicción | HTTP 200 | Aprobado |
| JSON inválido | HTTP 422 | HTTP 422 | Aprobado |
| Modelo registrado | Alias champion | champion, versión 1 | Aprobado |
| Endpoint activo | InService | InService | Aprobado |

La solicitud válida devolvió una probabilidad de fuga de `0.2137615612` (21.38 %) para el cliente sintético evaluado.

La solicitud inválida permitió verificar las validaciones del contrato de entrada, identificando dos errores:

- Ausencia de la variable obligatoria `EDAD`.
- Valor no numérico en la variable `ANTIGUEDAD`.

### 3. Medición de latencia

Se ejecutaron 11 solicitudes consecutivas mediante Boto3 contra el endpoint de SageMaker Serverless.

La primera solicitud se analizó por separado debido a su latencia significativamente mayor.

#### 3.1. Resultados por solicitud

| Solicitud | HTTP | Latencia (ms) |
|---|---|---:|
| 1 | 200 | 20891.46 |
| 2 | 200 | 212.47 |
| 3 | 200 | 214.19 |
| 4 | 200 | 217.21 |
| 5 | 200 | 212.13 |
| 6 | 200 | 214.47 |
| 7 | 200 | 207.24 |
| 8 | 200 | 218.16 |
| 9 | 200 | 212.58 |
| 10 | 200 | 289.29 |
| 11 | 200 | 213.84 |

#### 3.2. Indicadores de rendimiento

| Indicador | Resultado |
|---|---:|
| Total de solicitudes | 11 |
| Solicitudes exitosas | 11 |
| Tasa de errores observada | 0 % |
| Latencia primera solicitud | 20891.46 ms |
| Latencia promedio posterior | 221.16 ms |
| Latencia mediana posterior | 214.02 ms |
| Latencia P95 posterior | 289.29 ms |
| Latencia máxima posterior | 289.29 ms |

Los indicadores promedio, mediana, P95 y máxima se calcularon sobre las 10 solicitudes posteriores a la primera.

El percentil P95 se calculó mediante el método de rango más cercano.

### 4. Análisis de resultados

La primera solicitud presentó una latencia de aproximadamente 20.89 segundos, significativamente superior al promedio de 221.16 milisegundos registrado en las 10 solicitudes posteriores.

Este comportamiento es consistente con un arranque en frío (*cold start*) de SageMaker Serverless, durante el cual AWS puede necesitar iniciar el entorno de ejecución y cargar el modelo.

Las métricas de Amazon CloudWatch confirmaron la presencia de arranques en frío, con un `ModelSetupTime` máximo de 20,147.80 ms y un `OverheadLatency` máximo de 20,619.61 ms.

Las solicitudes posteriores presentaron tiempos de respuesta entre 207.24 y 289.29 milisegundos.

Es importante precisar que estas mediciones representan la latencia extremo a extremo observada desde el cliente Python mediante Boto3. Incluyen la comunicación con AWS y no corresponden exclusivamente al tiempo de inferencia del modelo.

### 5. Conclusiones

- El endpoint online se encuentra operativo en SageMaker.
- Las solicitudes válidas generan predicciones correctamente.
- Las solicitudes inválidas son rechazadas mediante HTTP 422, con mensajes descriptivos.
- Las 11 solicitudes de la prueba de latencia fueron exitosas.
- La latencia promedio de las 10 solicitudes posteriores fue de 221.16 ms.
- Se confirmó la presencia de arranques en frío mediante Amazon CloudWatch.
- Los resultados constituyen una referencia inicial de rendimiento; no se realizaron pruebas de concurrencia.

### 6. Validación de métricas con Amazon CloudWatch

Se consultaron las métricas oficiales de Amazon SageMaker para el endpoint `equipo1-bank-attrition-online`, en estado `InService`, con variante `AllTraffic`.

Los resultados confirmaron la existencia de tiempos de preparación elevados asociados al arranque en frío del entorno Serverless.

#### 6.1. Resultados de CloudWatch

| Indicador | Resultado |
|---|---:|
| Mayor ModelSetupTime | 20,147.80 ms |
| Mayor OverheadLatency | 20,619.61 ms |
| ModelLatency en dos solicitudes individuales | 1.77 y 2.05 ms |
| Invocaciones registradas | 14 |
| Errores HTTP 4XX registrados | 2 |
| Errores HTTP 5XX registrados | 0 |

Los errores HTTP 4XX son coherentes con las pruebas de validación de entradas inválidas realizadas durante R8.

#### 6.2. Análisis del cold start

CloudWatch registró tiempos de preparación de recursos (`ModelSetupTime`) de:

- 20,147.80 ms
- 15,179.44 ms
- 18,152.42 ms

Asimismo, `OverheadLatency` alcanzó un máximo de 20,619.61 ms.

Estos resultados confirman que se produjeron arranques en frío en el endpoint Serverless.

En contraste, las solicitudes posteriores de la prueba local registraron una latencia promedio extremo a extremo de 221.16 ms.

Las métricas de CloudWatch están agregadas por intervalos de un minuto, por lo que no deben compararse directamente como si todas correspondieran a una misma solicitud individual.

#### 6.3. Conclusión del monitoreo de rendimiento

El endpoint online funciona correctamente y genera predicciones mediante HTTP 200, mientras que las entradas inválidas se rechazan mediante HTTP 422.

La principal limitación de rendimiento identificada es el tiempo de arranque en frío de SageMaker Serverless, que puede superar los 20 segundos.

Las solicitudes consecutivas posteriores presentan una latencia considerablemente menor.

Esta evidencia permite caracterizar el rendimiento inicial del servicio y establecer una referencia para futuras mejoras de infraestructura y monitoreo.

## R9 · Data drift (paso del batch)

Reporte `monitoring/202408/drift_202408_20261124_v1.json`:

- PSI del score: **0,0007, estable**.
- 58 variables: todas estables. La de mayor PSI es `NRO_ENTID_SSFF_MENOS2`, con 0,0008.
- Lectura: el dataset de aplicación (OOT) y el de entrenamiento tienen el **mismo corte**, 202408 (ver la corrección
  de `CODMES` en [contrato_datos.md](contrato_datos.md)), y salen de la misma población. Por eso se espera un PSI
  cercano a 0. El semáforo y el reporte quedan listos para detectar drift cuando llegue un mes nuevo en
  `raw/<yyyymm>/`.
