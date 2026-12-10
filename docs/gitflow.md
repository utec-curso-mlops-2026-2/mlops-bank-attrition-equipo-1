
# R1 · Git / GitHub: configuración paso a paso

1. **Repo desde plantilla**: en `utec-curso-mlops-2026-2/mlops-bank-attrition-template` → *Use this template* →
   owner `utec-curso-mlops-2026-2`, nombre `mlops-bank-attrition-equipo-1`.
   Invitar a Renzo y Fabrizio con permiso *Write*.

2. **Ramas**: `master` (producción), `develop` (integración), `feature/<descripcion>` (trabajo).
   ```bash
   git clone <url> && cd <repo>
   git checkout -b develop && git push -u origin develop
   git checkout -b feature/pipeline-entrenamiento develop
   ```

3. **Protección** (Settings → Branches / Rules) para `master` y `develop`:
   *Require a pull request before merging* (2 aprobaciones), *Require status checks* (`Instalación, lint y pruebas`),
   *Block force pushes*. Equivalente por CLI (si tienes permisos de admin):
   ```bash
   gh api -X PUT repos/<org>/<repo>/branches/develop/protection --input - <<'JSON'
   {"required_status_checks":{"strict":true,"contexts":["Instalación, lint y pruebas"]},
    "enforce_admins":false,
    "required_pull_request_reviews":{"required_approving_review_count":2},
    "restrictions":null}
   JSON
   ```
   Repetir con `master`. Si el plan del repo no permite reglas, documentarlo en `docs/decisiones.md`.

4. **Commits** atómicos con Conventional Commits: `feat: ...`, `fix: ...`, `docs: ...`, `test: ...`, `chore: ...`.

5. **PRs**: `feature/*` → `develop` (revisado por otros integrantes) y `develop` → `master` (release). Todos los integrantes
   deben tener commits y PRs propios: repartan al menos un PR por persona (p. ej. Renzo revisa R3, Fabrizio revisa R5).

6. `.gitignore` ya excluye datos, modelos serializados, entornos virtuales, `mlruns/` y credenciales; no lo debiliten.

## Planificación inicial de Pull Requests

| Rama | Contenido |
|---|---|
| `feature/estructura-y-config` | config.yaml, data.py, features.py, tests de features |
| `feature/pipeline-entrenamiento` | models, metrics, train |
| `feature/mlflow-registry` | tracking, pyfunc_model, registry, tests e2e |
| `feature/docs-r1-r5` | README, runbooks, contrato de modelo |

## Implementación y validación de GitFlow (R1)

Se implementó la estrategia GitFlow mediante las ramas `master`, `develop` y `feature/*`, utilizando Pull Requests para integrar los cambios del proyecto.

- **Ramas feature:** desarrollo independiente de funcionalidades y documentación.
- **Rama develop:** integración de los componentes y validación mediante CI.
- **Rama master:** versión de producción utilizada para el despliegue.
- **Protección:** dos aprobaciones y ejecución satisfactoria del CI antes de integrar los Pull Requests.
- **Trazabilidad:** commits, revisiones y resultados de pruebas registrados en GitHub.

### Flujo de integración Mlops

```text
feature/* → Pull Request → develop
                              |
                              v
                       Pull Request
                              |
                              v
                            master
                              |
                              v
                     GitHub Actions CD
                              |
                              v
                      Despliegue AWS
                      /            \
                     v              v
              Batch (R7)       Online (R8)
```

El workflow `ci.yml` valida automáticamente los cambios mediante Ruff y Pytest.

La integración a `master` activa `cd.yml`, que automatiza la publicación de imágenes Docker en Amazon ECR y el despliegue de los componentes batch y online de SageMaker.

Las evidencias de CI/CD y las ejecuciones del proyecto se documentan en [evidencias.md](evidencias.md).
