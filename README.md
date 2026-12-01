
# Trabajo Integrador MLOps · Fuga de clientes de UTEC Bank

Solución MLOps de punta a punta para predecir la probabilidad de fuga (*attrition*) a 6 meses: datos versionados en S3, pipeline de entrenamiento modular, trazabilidad en MLflow, Model Registry con alias, CI/CD con GitHub Actions e inferencia batch y online en AWS.

Curso MLOps UTEC Posgrado 2026-2.

## Equipo y roles

| Integrante | Rol |
|---|---|
| Fernando | MLOps Engineer – Platform & Integration (R1–R5: repositorio, pipeline, datos, MLflow y Registry) |
| Renzo | Data & Automation |
| Fabrizio | Modeling & Deployment |

## Estado por requerimiento

| Req. | Estado |
|---|---|
| **R1 Git/GitHub** | GitFlow implementado con ramas `feature/*`, `develop` y `master`, Pull Requests, revisiones y CI obligatorio. Ver [docs/gitflow.md](docs/gitflow.md). |
| **R2 Pipeline** | Entrenamiento y comparación de tres modelos, con AUC test ≈ 0,85. Preparación de features y validaciones automatizadas. Ver [docs/eda_calidad_datos.md](docs/eda_calidad_datos.md). |
| **R3 Datos** | Datos versionados en S3 `raw/<yyyymm>/`, manifiesto con SHA-256 y VersionId. Feature Store opcional, no implementado. Ver [docs/datos_s3.md](docs/datos_s3.md). |
| **R4 MLflow** | Servidor remoto en EC2, con autenticación, experimentos, métricas y artefactos almacenados en S3. Ver [docs/mlflow_server.md](docs/mlflow_server.md). |
| **R5 Registry** | Modelo pyfunc con preprocesamiento, signature, alias `champion`/`challenger` y gate de calidad. |
| **R6 CI/CD** | CI, entrenamiento automatizado y CD de batch/online mediante GitHub Actions. **Despliegue final validado desde `master`**. Ver [docs/cicd.md](docs/cicd.md). |
| **R7 Batch** | SageMaker Pipeline: Prepare → Batch Transform → Publish, con EventBridge Scheduler, resultados en S3 y logs en CloudWatch. Implementado y validado. |
| **R8 API** | Endpoint `equipo1-bank-attrition-online` en SageMaker Serverless. Inferencia JSON, validaciones HTTP 200/422 y despliegue automatizado. Implementado y validado. |
| **R9 Monitoreo** | PSI por variable y score, con semáforo y reportes en S3/MLflow. Plan de model/concept drift con etiquetas diferidas a 6 meses para el informe final. |
| **R10 Documentación** | Arquitectura, contratos, procedimientos operativos, pruebas y evidencias documentadas. Ver [docs/arquitectura.md](docs/arquitectura.md). |

### Evidencia del despliegue final

El workflow `cd.yml` se ejecutó exitosamente desde `master`, completando:

- Validación de código mediante Ruff y Pytest.
- Construcción y publicación de Docker en Amazon ECR.
- Despliegue del SageMaker Model y pipeline batch.
- Ejecución posterior del pipeline batch.
- Creación o actualización del endpoint online y pruebas HTTP 200/422.

**Ejecución verificada:** [GitHub Actions – Run 46728915478](https://github.com/utec-curso-mlops-2026-2/mlops-bank-attrition-equipo-1/actions/runs/46728915478).

Las evidencias detalladas se encuentran en [docs/evidencias.md](docs/evidencias.md).

## Estructura

```text
config/config.yaml        Parámetros: rutas, semillas, hiperparámetros y umbrales
src/bank_attrition/       Datos, features, modelos, entrenamiento, MLflow,
                          Registry, scoring, batch, serve, monitoring,
                          aws_batch y aws_online
infra/                    Roles IAM y scripts AWS (MLflow, GitHub OIDC, SageMaker)
Dockerfile                Imagen única de inferencia batch y online
tests/                    Pruebas automatizadas con pytest
docs/                     Arquitectura, contratos, decisiones y evidencias
examples/                 Solicitudes y respuestas JSON de ejemplo
.github/workflows/        ci.yml, train.yml y cd.yml
```

**Operación y traspaso:** recursos AWS, accesos, costos y procedimientos en [docs/despliegue.md](docs/despliegue.md).

Decisiones de diseño en [docs/decisiones.md](docs/decisiones.md).

## Requisitos y configuración

```bash
python -m venv .venv && source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

export AWS_PROFILE=mlops-labs
export AWS_DEFAULT_REGION=us-east-1
export MLFLOW_TRACKING_URI=http://50.16.69.79:5000
export MLFLOW_EXPERIMENT_NAME=equipo-1-fuga
export MLFLOW_TRACKING_USERNAME=$(aws ssm get-parameter --name /equipo1/mlflow/admin-username --query Parameter.Value --output text)
export MLFLOW_TRACKING_PASSWORD=$(aws ssm get-parameter --name /equipo1/mlflow/admin-password --with-decryption --query Parameter.Value --output text)
export MLOPS_DATA_BUCKET=equipo-1-mlops-bank-attrition-654654589924
```

Las versiones para PowerShell están en [docs/mlflow_server.md](docs/mlflow_server.md).

Las credenciales se administran mediante AWS SSO, SSM Parameter Store y GitHub Actions Secrets; no se almacenan en el repositorio.

Sin `MLFLOW_TRACKING_URI`, el pipeline utiliza SQLite local (solo desarrollo; R4 requiere un servidor remoto compartido).

## Cómo ejecutar

```bash
export MLOPS_DATA_SOURCE=s3

# Entrenar tres modelos, evaluar y registrar
python -m bank_attrition.train --config config/config.yaml

# Promover challenger a champion si cumple el gate
python -m bank_attrition.registry promote

# Consultar el contrato del modelo
python -m bank_attrition.registry contract

# Scorear el dataset OOT
python -m bank_attrition.score --config config/config.yaml

# Actualizar el manifiesto de datos
python -m bank_attrition.data manifest

# Ejecutar el pipeline batch en SageMaker
python -m bank_attrition.aws_batch run --wait

# Consultar el endpoint online
python -m bank_attrition.aws_online status

# Ejecutar una predicción online
python -m bank_attrition.aws_online invoke --file examples/request.json

# Ejecutar pruebas
python -m pytest -q
python -m ruff check .
```

## Inferencia online (R8)

El endpoint `equipo1-bank-attrition-online` utiliza Amazon SageMaker Serverless, con 3072 MB de memoria y concurrencia máxima de 1.

El servicio carga el modelo `bank-attrition-churn` desde MLflow mediante el alias `champion`.

**Contrato de inferencia:**

| Elemento | Descripción |
|---|---|
| Entrada | JSON con las variables requeridas por el modelo |
| Respuesta válida | HTTP 200, probabilidad de fuga y versión del modelo |
| Entrada inválida | HTTP 422, con detalle del error |
| Despliegue | Automático mediante `cd.yml` desde `master` |

**Ejemplo de ejecución:**

```bash
python -m bank_attrition.aws_online invoke --file examples/request.json
```

Las solicitudes y respuestas de referencia están disponibles en [examples/](examples/). El contrato técnico se documenta en [docs/contrato_modelo.md](docs/contrato_modelo.md).

## Salida del scoreo (OOT / batch)

Los resultados se almacenan en:

`s3://<bucket>/scores/<yyyymm>/scores_<yyyymm>_<yyyymmdd>_v<version>.csv`

Se genera una lista de clientes ordenada de mayor a menor probabilidad de fuga.

| Columna | Descripción |
|---|---|
| `ID_CORRELATIVO`, `CODMES` | Cliente y mes de corte |
| `probabilidad_fuga` | Probabilidad de fuga a 6 meses (0–1) |
| `decil_riesgo` | Decil relativo: 10 = mayor riesgo; 1 = menor |
| `segmento_riesgo` | `Alto` (deciles 9–10), `Medio` (6–8), `Bajo` (1–5) |
| `fecha_score`, `modelo_nombre`, `modelo_version`, `modelo_alias` | Trazabilidad de la predicción |

Opciones del scoreo local:

- `--alias challenger`: utiliza el modelo con alias `challenger`.
- `--no-upload`: evita subir los resultados a S3.

Cada ejecución registra un run `score-<yyyymm>-<fecha>` en MLflow con la distribución del score y el resumen por decil.

## Flujo del pipeline

1. **Datos:** descarga de `raw/<yyyymm>/` desde S3 y validación mediante SHA-256.
2. **Features:** agregación de requerimientos en ventanas temporales sin fuga de información.
3. **Preparación:** split estratificado e imputación dentro del pipeline, ajustada únicamente con entrenamiento.
4. **Modelado:** comparación de regresión logística, random forest y gradient boosting mediante validación cruzada.
5. **Evaluación:** AUC, Gini, KS, lift y captura de fugas en los percentiles de mayor riesgo.
6. **MLflow:** registro de experimentos, métricas, artefactos y trazabilidad de datos y commits.
7. **Model Registry:** registro de versiones con signature, contrato y gate de calidad.
8. **Scoring:** carga del modelo por alias, aplicación de features y generación de predicciones priorizadas.
9. **Batch R7:** ejecución de Prepare → Batch Transform → Publish mediante SageMaker Pipeline y EventBridge Scheduler.
10. **Online R8:** inferencia JSON mediante SageMaker Serverless, con validación de entradas.
11. **Monitoreo R9:** cálculo de PSI por variable y score, con resultados en S3 y MLflow.
12. **CI/CD R6:** validación automática de PRs y despliegue batch/online desde `master` mediante GitHub Actions.

## Documentación técnica

| Documento | Contenido |
|---|---|
| [Arquitectura](docs/arquitectura.md) | Diagrama y componentes MLOps |
| [GitFlow](docs/gitflow.md) | Ramas, PRs y protección |
| [Datos S3](docs/datos_s3.md) | Versionamiento y reproducibilidad |
| [Servidor MLflow](docs/mlflow_server.md) | Infraestructura y operación |
| [Contrato del modelo](docs/contrato_modelo.md) | Entradas, salidas y validaciones |
| [CI/CD](docs/cicd.md) | Workflows y despliegue automatizado |
| [Batch SageMaker](docs/batch_sagemaker.md) | Pipeline R7 y monitoreo R9 |
| [Despliegue](docs/despliegue.md) | Operación y recursos AWS |
| [Evidencias](docs/evidencias.md) | Pruebas, métricas y enlaces verificables |
| [Decisiones técnicas](docs/decisiones.md) | Justificaciones y alternativas |

## Uso de IA

Se utilizó un asistente de IA para apoyar la estructuración del código y la documentación. El equipo revisó el código y puede explicar su funcionamiento.
