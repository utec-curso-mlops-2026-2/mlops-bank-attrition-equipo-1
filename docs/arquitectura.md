
# Arquitectura MLOps · Bank Attrition

## 1. Descripción general

La solución implementa un flujo MLOps para predecir la fuga de clientes bancarios a seis meses, integrando entrenamiento, registro de modelos, inferencia batch y online, automatización y monitoreo.

La infraestructura utiliza AWS (`us-east-1`), GitHub Actions, Docker y MLflow remoto.

## 2. Diagrama de arquitectura

```mermaid
flowchart TD
    GH["GitHub · Repositorio GitFlow"]
    CI["GitHub Actions · CI"]
    TR["GitHub Actions · Entrenamiento"]
    CD["GitHub Actions · CD desde master"]

    S3["Amazon S3 · Datos versionados"]
    TRAIN["Python · Entrenamiento y evaluación"]
    ML["MLflow en EC2 · Tracking y Model Registry"]
    ECR["Amazon ECR · Imágenes Docker"]
    SM["SageMaker Model versionado"]

    SCH["EventBridge Scheduler · Mensual"]
    BATCH["SageMaker Pipeline R7 · Prepare → Transform → Publish"]
    ONLINE["SageMaker Serverless R8 · Endpoint online"]
    OUT["Amazon S3 · Scores y reportes PSI"]
    CW["Amazon CloudWatch · Logs y métricas"]

    GH -->|"Pull Request"| CI
    GH -->|"Ejecución manual"| TR
    GH -->|"Merge a master"| CD

    S3 --> TRAIN
    TR --> TRAIN
    TRAIN --> ML

    CD --> ECR
    ECR --> SM
    ML -.->|"Carga de modelo champion"| BATCH
    ML -.->|"Carga de modelo champion"| ONLINE
    SM --> BATCH
    SM --> ONLINE

    SCH --> BATCH
    S3 --> BATCH
    BATCH --> OUT

    ONLINE -->|"JSON → probabilidad de fuga"| CLIENT["Cliente API"]
    CLIENT -->|"Solicitud JSON"| ONLINE

    BATCH --> CW
    ONLINE --> CW
```

## 3. Componentes y responsabilidades

| Componente | Responsabilidad |
|---|---|
| **Amazon S3** | Almacenar datasets versionados, datos de entrada, resultados batch y reportes de monitoreo. |
| **Python / Scikit-learn** | Preparación de features, entrenamiento, comparación y evaluación de modelos. |
| **MLflow en EC2** | Registrar experimentos, métricas, artefactos y versiones del modelo mediante alias `champion` y `challenger`. |
| **GitHub Actions** | Ejecutar CI, entrenamiento bajo demanda y CD asociado a `master`. |
| **Amazon ECR** | Almacenar imágenes Docker versionadas por commit. |
| **SageMaker Pipeline (R7)** | Ejecutar las etapas Prepare, Batch Transform y Publish. |
| **EventBridge Scheduler** | Programar la ejecución mensual del pipeline batch. |
| **SageMaker Serverless (R8)** | Proporcionar inferencia online mediante solicitudes JSON con validación de entradas. |
| **Monitoreo PSI (R9)** | Medir cambios en las distribuciones de variables y scores; almacenar resultados en S3 y MLflow. |
| **Amazon CloudWatch** | Centralizar logs y métricas de los servicios SageMaker. |

## 4. Flujos principales

1. **Entrenamiento:** datos desde S3 → preparación de features → entrenamiento y evaluación → registro del modelo en MLflow.
2. **CI/CD:** Pull Request → Ruff y Pytest; integración a `master` → construcción de imagen Docker en ECR → despliegue batch (R7) y online (R8).
3. **Inferencia batch:** EventBridge Scheduler → SageMaker Pipeline → predicciones y reportes PSI en S3.
4. **Inferencia online:** solicitud JSON → SageMaker Serverless → validación → probabilidad de fuga y versión del modelo.
5. **Monitoreo:** cálculo de PSI en cada ejecución batch; seguimiento del rendimiento predictivo cuando estén disponibles las etiquetas reales, seis meses después.

## 5. Estado de implementación


## 5. Estado de implementación

La arquitectura MLOps se encuentra completamente implementada y validada en AWS (`us-east-1`).

Los componentes de datos, entrenamiento, MLflow, inferencia batch (R7), inferencia online (R8) y monitoreo PSI (R9) están operativos.

El workflow de **CI/CD (R6)** fue validado exitosamente mediante GitHub Actions tras la integración a `master`, verificando:

- Ejecución correcta de Ruff y Pytest.
- Construcción y publicación de la imagen Docker versionada en Amazon ECR.
- Despliegue del SageMaker Model y pipeline batch.
- Creación o actualización automática del endpoint SageMaker Serverless.
- Estado `InService` y pruebas de inferencia HTTP 200 y 422.

La inferencia batch se encuentra integrada con EventBridge Scheduler para su ejecución mensual y con el monitoreo PSI, cuyos resultados se almacenan en S3 y MLflow.

El seguimiento del desempeño predictivo con etiquetas reales disponibles seis meses después forma parte del plan de monitoreo del modelo.

Para procedimientos y evidencias, consultar [despliegue.md](despliegue.md), [cicd.md](cicd.md) y [evidencias.md](evidencias.md).
