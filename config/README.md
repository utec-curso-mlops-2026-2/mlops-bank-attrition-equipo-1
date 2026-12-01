
# Configuración del proyecto

Este directorio contiene `config.yaml`, archivo central de configuración del proyecto MLOps Bank Attrition.

## Configuración principal

El archivo permite definir parámetros relacionados con:

- **Datos:** rutas, fuentes de información y correcciones de `CODMES`.
- **Entrenamiento:** parámetros para entrenar y evaluar los modelos.
- **Validación:** métricas y umbrales de calidad.
- **MLflow:** configuración del seguimiento de experimentos y registro de modelos.

## Seguridad

Las credenciales de AWS y MLflow no se almacenan en `config.yaml` ni en el repositorio. Se administran mediante variables de entorno, AWS SSO, AWS Systems Manager Parameter Store y GitHub Actions Secrets.

## Uso

Los módulos del proyecto utilizan esta configuración para mantener parámetros centralizados y reproducibles.
