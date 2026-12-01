
# Pruebas automatizadas

Este directorio contiene las pruebas desarrolladas con **pytest** para validar los componentes del proyecto MLOps Bank Attrition.

## Cobertura de pruebas

| Componente | Validaciones |
|---|---|
| Datos y features | Integridad de datos, agregaciones temporales y prevención de fugas de información |
| Entrenamiento | Ejecución del pipeline y validación de resultados |
| MLflow | Registro y gestión de modelos |
| Inferencia batch (R7) | Configuración y ejecución del procesamiento batch |
| Inferencia online (R8) | Creación, actualización e idempotencia del endpoint SageMaker |

## Ejecución

Desde la raíz del repositorio:

```bash
python -m pytest -q
```

Para comprobar también el estilo del código:

```bash
python -m ruff check .
```

Las pruebas se ejecutan automáticamente mediante **GitHub Actions** en el workflow `ci.yml`, como parte de la validación de los Pull Requests.

Las pruebas unitarias utilizan datos simulados y mocks cuando corresponde; las validaciones reales de servicios AWS se documentan en [evidencias.md](../docs/evidencias.md).
