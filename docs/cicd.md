
# R6 · CI/CD con GitHub Actions

| Workflow | Disparador | Qué hace | Estado |
|---|---|---|---|
| `ci.yml` | PR y push a `develop`/`master` | Instalación, `ruff` y `pytest`. Es un **check obligatorio** del ruleset: si falla, el PR no se puede integrar | Activo y validado |
| `train.yml` | Manual (`workflow_dispatch`) | Pruebas → entrenamiento contra MLflow remoto con datos de S3 → registro con gate y alias → prueba de humo de scoreo | Activo y validado |
| `cd.yml` | Push a `master` (merge de un PR) y manual | Pruebas → Docker en ECR → SageMaker Model → Pipeline batch y Scheduler (R7) → endpoint Serverless (R8) → pruebas posteriores | Activo y validado |

## Acceso a AWS sin claves: OIDC

GitHub Actions asume el rol **`equipo1-github-actions-role`** con credenciales temporales (1 h). En el repo no hay
claves de AWS. La definición del rol está en [`infra/github-actions/`](../infra/github-actions/).

- **Confianza**: solo este repositorio, desde las ramas `develop`, `master` y `feature/*`, y desde el environment
  `production`.
  - El repo usa el formato de *subject* **inmutable** de GitHub (`repo:<org>@<id>/<repo>@<id>:ref:...`, ver
    `gh api repos/<org>/<repo>/actions/oidc/customization/sub`). La política acepta ese formato y también el clásico.
  - Una política escrita solo con `repo:<org>/<repo>:...` **no funciona** en este repo.
  - Nuestro permiso SSO puede crear roles, pero no editar su política de confianza después (`UpdateAssumeRolePolicy`
    solo aplica a `mlops-s13-*`). Para cambiarla hay que recrear el rol.
- **Permisos** (mínimos):
  - `equipo1-train`: leer `raw/*` del bucket de datos.
  - `equipo1-github-actions-deploy` ([`iam-policy-deploy.json`](../infra/github-actions/iam-policy-deploy.json)):
    publicar en ECR, crear o actualizar SageMaker Models, Pipeline batch, schedules `equipo1-batch-*`
    y el endpoint online `equipo1-bank-attrition-online`, además de pasar únicamente los roles autorizados.

- El job de despliegue usa el environment **`production`**, así que el token OIDC lleva ese *subject*.

## Variables y secretos (Settings → Secrets and variables → Actions)

| Nombre | Tipo | Valor / origen |
|---|---|---|
| `AWS_ROLE_ARN` | variable | `arn:aws:iam::654654589924:role/equipo1-github-actions-role` |
| `AWS_REGION` | variable | `us-east-1` |
| `MLOPS_DATA_BUCKET` | variable | `equipo-1-mlops-bank-attrition-654654589924` |
| `MLFLOW_TRACKING_URI` | variable | `http://50.16.69.79:5000` |
| `MLFLOW_EXPERIMENT_NAME` | variable | `equipo-1-fuga` |
| `MLFLOW_TRACKING_USERNAME` | variable | `admin` |
| `MLFLOW_TRACKING_PASSWORD` | **secret** | copia de SSM `/equipo1/mlflow/admin-password` |
| `ECR_REPOSITORY` | variable | `equipo1-bank-attrition` |
| `SAGEMAKER_ROLE_ARN` | variable | `arn:aws:iam::654654589924:role/equipo1-sagemaker-execution-role` |
| `SCHEDULER_ROLE_ARN` | variable | `arn:aws:iam::654654589924:role/equipo1-scheduler-batch-role` |

En AWS, los contenedores de SageMaker **no** reciben la contraseña: la leen de SSM con su rol.

Los valores sensibles solo se pasan a los jobs que los necesitan. El job de pruebas no los recibe.

## `train.yml`

```text
tests ──► train ──(outputs: run_id, model_version, validation, alias, test_auc)──► smoke-score
           └─ artefacto train-result-<run>.json          └─ artefacto score-summary-<run>.json
```

1. **tests**: `ruff` y `pytest`.
2. **train**:
   - Entra a AWS por OIDC.
   - Verifica que el servidor MLflow responda. Si la EC2 está apagada, falla con un mensaje claro.
   - Entrena con `MLOPS_DATA_SOURCE=s3`, registra en el Registry (gate de calidad y alias `champion`/`challenger`) y
     publica los **outputs** y un **artefacto** JSON. También deja un resumen en la página del run.
3. **smoke-score**:
   - Solo corre si el gate no falló.
   - Usa los outputs de `train`.
   - Carga el modelo **por alias** (input `score_alias`) y scorea el OOT sin subir nada a S3.
   - Valida que haya filas y 10 deciles, y guarda el resumen por decil. Los artefactos **no contienen datos de clientes**.

**Cómo lanzarlo**: Actions → *Entrenamiento (R6)* → *Run workflow*, eligiendo la rama y los inputs `register` y
`score_alias`. También desde la terminal:

```bash
gh workflow run train.yml --ref develop -f register=true -f score_alias=champion
gh run watch
```

## Problemas encontrados

| Síntoma | Causa | Solución |
|---|---|---|
| `401 You are not authenticated` en el job `train` | El secret se había guardado desde PowerShell con un salto de línea al final | Volver a cargarlo sin salto de línea: `aws ssm get-parameter ... --output text \| tr -d '\r\n' \| gh secret set MLFLOW_TRACKING_PASSWORD` |
| `ParameterNotFound` al leer `/equipo1/...` desde **Git Bash** en Windows | Git Bash convierte los argumentos que empiezan con `/` en rutas de Windows | `export MSYS_NO_PATHCONV=1` antes del comando, o usar PowerShell |

## `cd.yml`

El workflow integra el despliegue de inferencia batch (R7) e inferencia online (R8), reutilizando la imagen Docker y el SageMaker Model versionados.

```text
Push a master / workflow_dispatch
              |
              v
         tests
     (Ruff + Pytest)
              |
              v
          image
    (Docker + Amazon ECR)
              |
              v
        deploy-batch
    (Model + Pipeline + Scheduler)
         /          \
        v            v
   test-batch       online
        |            |
        v            v
  Pipeline R7     Endpoint R8
  Prepare         Serverless
     |               |
  Transform       InService
     |               |
  Publish         HTTP 200 / 422
     |
  Scores + PSI
```

- Las imágenes se etiquetan con el commit y el repositorio ECR es **inmutable**. Si se relanza el mismo commit, se reutiliza la imagen.
- Cada commit tiene su propio SageMaker Model (`equipo1-bank-attrition-<commit>`). El pipeline batch y el despliegue online reutilizan el modelo correspondiente.
- `deploy-batch` configura el Model, Pipeline y Scheduler mensual.
- `test-batch` ejecuta una prueba completa del pipeline.
- `online` crea o actualiza el endpoint SageMaker Serverless y verifica su funcionamiento.
- En ejecuciones manuales, el despliegue online requiere habilitar el input `deploy_online`.
- Detalle del batch: [batch_sagemaker.md](batch_sagemaker.md).

## Ampliación R6/R8 · Despliegue online automatizado

Se incorporó la inferencia online mediante **AWS SageMaker Serverless**, conservando la implementación batch de R7.

### Cambios implementados

- **Despliegue versionado:** imagen Docker de ECR vinculada al commit de Git.
- **Reutilización de R7:** `aws_batch.ensure_model()` crea o recupera el SageMaker Model.
- **Actualización automática:** `aws_online.py` utiliza `CreateEndpoint` o `UpdateEndpoint`.
- **Idempotencia:** evita actualizar el endpoint si ya utiliza la configuración esperada.
- **Pruebas posteriores:** verifica `InService` y respuestas HTTP 200 y 422.
- **Seguridad:** permisos IAM limitados a los recursos online del equipo.

### Validación final del CI/CD

Se validó exitosamente la ejecución completa de `cd.yml` desde GitHub Actions después de integrar los cambios a `master`.

| Validación | Resultado |
|---|---|
| Ruff, Pytest y Actionlint | Aprobados |
| Autenticación AWS mediante OIDC | Correcta |
| Construcción y publicación Docker en ECR | Exitosa |
| Despliegue SageMaker Model y Pipeline R7 | Exitoso |
| Ejecución posterior del pipeline batch | Exitosa |
| Despliegue automático del endpoint R8 | Exitoso |
| Endpoint SageMaker | `InService` |
| Inferencia válida e inválida | HTTP 200 y 422 |
| Permisos IAM | Verificados |
| Despliegue idempotente | `sin_cambios` verificado |

El workflow permite desplegar ambos modos de inferencia desde un mismo proceso automatizado, manteniendo trazabilidad por commit y evitando credenciales permanentes en el repositorio.

Las evidencias funcionales, de latencia y de monitoreo se encuentran en [evidencias.md](evidencias.md).
