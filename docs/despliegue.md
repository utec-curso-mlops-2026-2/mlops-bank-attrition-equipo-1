
# Despliegue y operación

Guía para operar los recursos implementados en AWS. El detalle de cada componente está en
[mlflow_server.md](mlflow_server.md), [datos_s3.md](datos_s3.md), [cicd.md](cicd.md) y
[batch_sagemaker.md](batch_sagemaker.md). Las decisiones de diseño están en [decisiones.md](decisiones.md).

## 1. Recursos en AWS

Cuenta compartida del curso, región `us-east-1`. Todos los recursos del equipo empiezan con `equipo1` o
`equipo-1`. **Ninguno guarda claves en el repo.**

| Recurso | Nombre | Para qué |
|---|---|---|
| Bucket S3 (versionado) | `equipo-1-mlops-bank-attrition-654654589924` | `raw/<yyyymm>/` datos crudos · `mlflow-artifacts/` · `batch/` intermedios · `scores/` salida batch · `monitoring/` drift |
| EC2 + Elastic IP | `equipo1-mlflow` (`i-0d95a741eb899609f`), `http://50.16.69.79:5000` | Servidor MLflow con basic-auth (usuario `admin`) |
| Parámetros SSM | `/equipo1/mlflow/admin-password`, `/equipo1/mlflow/flask-secret-key` | Credenciales de MLflow. **Leerlas de SSM, nunca copiarlas al chat ni al repo** |
| Rol OIDC de GitHub | `equipo1-github-actions-role` | `train.yml` y `cd.yml`. Políticas `equipo1-train` y `equipo1-github-actions-deploy` ([`infra/github-actions/`](../infra/github-actions/)) |
| ECR | `equipo1-bank-attrition` | Imagen de inferencia, una por commit (tags inmutables) |
| Roles de servicio | `equipo1-sagemaker-execution-role`, `equipo1-scheduler-batch-role` | Jobs de SageMaker y disparo del pipeline ([`infra/sagemaker/`](../infra/sagemaker/)) |
| SageMaker Pipeline | `equipo1-bank-attrition-batch` | Batch R7: preparar → Batch Transform → publicar |
| SageMaker Endpoint (R8) | `equipo1-bank-attrition-online` | Inferencia online Serverless (3072 MB, concurrencia máxima 1), modelo `champion` de MLflow |
| EventBridge Scheduler | `equipo1-batch-mensual` | Día 1 de cada mes, 06:00 (America/Lima) |
| Model Registry (MLflow) | `bank-attrition-churn` | Alias `champion` (v1) y `challenger` (v2) |

## 2. Acceso

1. `aws configure sso` con la URL y la región SSO del portal del curso, rol **PowerUserAccess**, región de recursos
   `us-east-1`. Después, `aws sso login --profile <perfil>`.
2. `python -m venv .venv`, activar el entorno y `pip install -e ".[dev]"`.
3. Variables mínimas para trabajar contra AWS y MLflow:

   ```bash
   export AWS_PROFILE=<perfil> AWS_DEFAULT_REGION=us-east-1
   export MLFLOW_TRACKING_URI=http://50.16.69.79:5000 MLFLOW_EXPERIMENT_NAME=equipo-1-fuga
   export MLFLOW_TRACKING_USERNAME=admin MLFLOW_AUTH_SSM_PARAMETER=/equipo1/mlflow/admin-password
   export MLOPS_DATA_SOURCE=s3 MLOPS_DATA_BUCKET=equipo-1-mlops-bank-attrition-654654589924
   ```

   Con `MLFLOW_AUTH_SSM_PARAMETER`, el código lee la contraseña de SSM con tus credenciales SSO. Para la interfaz web
   de MLflow, consúltala con `aws ssm get-parameter --name /equipo1/mlflow/admin-password --with-decryption`.

4. **Sin `MLFLOW_EXPERIMENT_NAME`, MLflow crea un experimento `bank-attrition` en el servidor compartido.**
   Defínela siempre.

## 3. Operación

| Tarea | Cómo |
|---|---|
| Entrenar y registrar | Actions → *Entrenamiento (R6)* → *Run workflow* (o `gh workflow run train.yml --ref develop`). En local: `python -m bank_attrition.train` |
| Promover challenger → champion | `python -m bank_attrition.registry promote` (respeta el gate) |
| Desplegar el batch | Automático al integrar a `master` (`cd.yml`). A mano: Actions → *Despliegue* → *Run workflow* |
| Ejecutar el batch ya | `python -m bank_attrition.aws_batch run --wait` (requiere además `SAGEMAKER_ROLE_ARN`, ver [batch_sagemaker.md](batch_sagemaker.md)) |
| Estado de la última ejecución | `python -m bank_attrition.aws_batch status`, o en la consola: SageMaker AI → Pipelines |
| Logs | CloudWatch → `/aws/sagemaker/ProcessingJobs`, `/aws/sagemaker/TransformJobs` (streams `pipelines-<ejecución>-*`) |
| Resultados | `s3://…/scores/<yyyymm>/`, `s3://…/monitoring/<yyyymm>/` y runs `batch-*` en MLflow (tag `stage=batch_inference`) |
| Nuevo mes de datos | Subir los archivos a `raw/<yyyymm>/`, actualizar `docs/manifiesto_datos.json` (`python -m bank_attrition.data manifest`) y ejecutar el pipeline con el parámetro `Release=<yyyymm>` |
| Consultar endpoint R8 | `python -m bank_attrition.aws_online status` |
| Ejecutar predicción online | `python -m bank_attrition.aws_online invoke --file examples/request.json` |
| Planificar despliegue online | `python -m bank_attrition.aws_online plan-version --image-uri "<IMAGE_URI>" --git-sha "<GIT_SHA>"` |
| Crear o actualizar endpoint R8 | `python -m bank_attrition.aws_online deploy-version --image-uri "<IMAGE_URI>" --git-sha "<GIT_SHA>"` |

## 4. Costos y encendido

| Recurso | Costo aproximado | Qué hacer |
|---|---|---|
| EC2 de MLflow (t3.small, 20 GB) | ~USD 15/mes encendida | Se puede apagar: `aws ec2 stop-instances --instance-ids i-0d95a741eb899609f`. **Prenderla antes de entrenar, ejecutar el batch o la demo** (`start-instances`). El servicio arranca solo |
| Elastic IP | ~USD 3,6/mes | Mantenerla: la URL de MLflow depende de ella |
| Pipeline batch | < USD 0,10 por ejecución | No deja nada encendido |
| Endpoint online (R8) | Depende del tipo | Se utiliza SageMaker Serverless, con cobro según uso y recursos consumidos. Un endpoint en tiempo real provisionado cobra por hora; **apagarlo después de la demo** si se utiliza esa modalidad |

## 5. Problemas conocidos

| Síntoma | Causa | Solución |
|---|---|---|
| `Unsupported manifest media type ... oci` al crear el Model | SageMaker no acepta imágenes con manifiesto OCI | Construir con `docker buildx build --provenance=false --sbom=false --output type=image,...,oci-mediatypes=false` (ya está en `cd.yml`) |
| El contenedor no responde `/ping` y en los logs aparece `HIDDEN_DUE_TO_SECURITY_REASONS` | SageMaker enmascara las variables del Model cuyo nombre contiene `PASSWORD`, `SECRET`, `TOKEN`... | No usar esas palabras en los nombres de variables (hay una prueba que lo verifica) |
| `AccessDenied` al cambiar la confianza de un rol | Nuestro permiso no incluye `UpdateAssumeRolePolicy` | Recrear el rol con la confianza completa desde el inicio |
| `ParameterNotFound` o rutas raras con `/equipo1/...` en **Git Bash** | Git Bash convierte los argumentos y variables que empiezan con `/` | `export MSYS_NO_PATHCONV=1`, o usar PowerShell |
| `401` de MLflow en GitHub Actions | Secret guardado con un salto de línea al final | Volver a cargarlo sin salto de línea (ver [cicd.md](cicd.md)) |

## 6. Estado de implementación

### R8 · Inferencia online

Se implementó y desplegó el endpoint `equipo1-bank-attrition-online` mediante **Amazon SageMaker Serverless**, utilizando el modelo `bank-attrition-churn` de MLflow (`champion`, versión 1).

La implementación incluye:

- Endpoint operativo en estado `InService`, con 3072 MB de memoria y concurrencia máxima de 1.
- Inferencia JSON con respuestas HTTP 200 y validaciones HTTP 422.
- Despliegue versionado e idempotente mediante `plan-version` y `deploy-version`.
- Permisos IAM configurados para administrar el endpoint.
- Integración del despliegue online en `cd.yml`, reutilizando el SageMaker Model de R7.

**Validaciones realizadas:** inferencia HTTP 200/422, latencia promedio posterior al primer arranque de 221.16 ms, identificación de cold starts mediante CloudWatch y operación `sin_cambios` para una versión ya desplegada.

### R9 · Monitoreo

Se implementó el cálculo automático del PSI por variable y del score en el pipeline batch, con reportes almacenados en S3 y métricas registradas en MLflow.

El plan de seguimiento de *model drift* y *concept drift*, considerando la disponibilidad de etiquetas reales seis meses después, se desarrolla en el informe final.

### R10 · Documentación y arquitectura

La documentación técnica del proyecto se encuentra en [arquitectura.md](arquitectura.md), [cicd.md](cicd.md), [batch_sagemaker.md](batch_sagemaker.md) y [evidencias.md](evidencias.md).

El despliegue automático de R7 y R8 fue validado exitosamente mediante GitHub Actions tras integrar los cambios a `master`, verificando:

- Construcción y publicación de la imagen Docker en Amazon ECR.
- Despliegue del SageMaker Model y ejecución del pipeline batch.
- Actualización automática del endpoint online hasta alcanzar `InService`.
- Pruebas de inferencia HTTP 200 y 422.

El informe final del equipo reúne las evidencias de los requisitos implementados, con un máximo de 10 páginas.
