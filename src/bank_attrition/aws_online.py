"""R8: despliegue controlado de inferencia online con SageMaker Serverless.

Usa un SageMaker Model del Equipo 1 que ya exista. No crea modelos, imágenes ni roles.

Ejemplos:
    python -m bank_attrition.aws_online plan
    python -m bank_attrition.aws_online deploy
    python -m bank_attrition.aws_online status
    python -m bank_attrition.aws_online invoke --file examples/request.json
    python -m bank_attrition.aws_online delete --confirm equipo1-bank-attrition-online

La operación deploy crea recursos facturables: revisar el plan antes de ejecutarla.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from botocore.exceptions import ClientError

REGION = "us-east-1"
ENDPOINT = "equipo1-bank-attrition-online"
MODEL = "equipo1-bank-attrition-2a3f860a9d4a"
# Configuración única por versión, para no modificar una configuración inmutable existente.
CONFIG = "equipo1-bank-attrition-online-2a3f860a9d4a-3072"
MEMORY_MB = 3072
MAX_CONCURRENCY = 1


def _clients():
    import boto3

    region = os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or REGION
    return (
        boto3.client("sagemaker", region_name=region),
        boto3.client("sagemaker-runtime", region_name=region),
    )


def _describe_or_none(client, method: str, key: str, name: str):
    try:
        return getattr(client, method)(**{key: name})
    except ClientError as exc:
        code = exc.response.get("Error", {}).get("Code", "")
        message = exc.response.get("Error", {}).get("Message", "").lower()
        if code in ("ValidationException", "ResourceNotFound", "ResourceNotFoundException") and (
            "not found" in message or "could not find" in message or "does not exist" in message
        ):
            return None
        raise


def plan(sm) -> dict:
    model = _describe_or_none(sm, "describe_model", "ModelName", MODEL)
    if not model:
        raise RuntimeError(f"No existe SageMaker Model {MODEL}; no se creará otro automáticamente")
    image = model.get("PrimaryContainer", {}).get("Image")
    if "equipo1-bank-attrition@sha256:" not in (image or ""):
        raise RuntimeError(f"Imagen inesperada en {MODEL}: {image!r}")
    current_config = _describe_or_none(sm, "describe_endpoint_config", "EndpointConfigName", CONFIG)
    current_endpoint = _describe_or_none(sm, "describe_endpoint", "EndpointName", ENDPOINT)
    return {
        "modelo": MODEL,
        "imagen": image,
        "rol": model.get("ExecutionRoleArn"),
        "endpoint": ENDPOINT,
        "endpoint_existente": current_endpoint.get("EndpointStatus") if current_endpoint else None,
        "configuracion": CONFIG,
        "configuracion_existe": bool(current_config),
        "memoria_mb": MEMORY_MB,
        "concurrencia_maxima": MAX_CONCURRENCY,
        "nota": "deploy crea un endpoint facturable; no modifica un endpoint ya existente",
    }


def _expected_variant() -> dict:
    return {
        "VariantName": "AllTraffic",
        "ModelName": MODEL,
        "ServerlessConfig": {"MemorySizeInMB": MEMORY_MB, "MaxConcurrency": MAX_CONCURRENCY},
    }


def deploy(sm):
    result = plan(sm)
    if result["endpoint_existente"] is not None:
        raise RuntimeError(f"El endpoint {ENDPOINT} ya existe ({result['endpoint_existente']}). No se actualiza automáticamente.")
    config = _describe_or_none(sm, "describe_endpoint_config", "EndpointConfigName", CONFIG)
    if config:
        variants = config.get("ProductionVariants", [])
        if len(variants) != 1 or any(variants[0].get(k) != v for k, v in _expected_variant().items()):
            raise RuntimeError(f"EndpointConfig {CONFIG} existe con una configuración diferente; revisión manual requerida")
    else:
        sm.create_endpoint_config(
            EndpointConfigName=CONFIG,
            ProductionVariants=[_expected_variant()],
            Tags=[{"Key": "project", "Value": "equipo1-bank-attrition"}, {"Key": "component", "Value": "R8-online"}],
        )
    # SageMaker recomienda confirmar visibilidad de la configuración antes de usarla.
    sm.describe_endpoint_config(EndpointConfigName=CONFIG)
    response = sm.create_endpoint(
        EndpointName=ENDPOINT,
        EndpointConfigName=CONFIG,
        Tags=[{"Key": "project", "Value": "equipo1-bank-attrition"}, {"Key": "component", "Value": "R8-online"}],
    )
    return {"endpoint_arn": response["EndpointArn"], "status": "Creating", "endpoint": ENDPOINT}


def status(sm):
    current = _describe_or_none(sm, "describe_endpoint", "EndpointName", ENDPOINT)
    if not current:
        return {"endpoint": ENDPOINT, "status": "NotFound"}
    return {
        "endpoint": ENDPOINT,
        "status": current["EndpointStatus"],
        "configuracion": current.get("EndpointConfigName"),
        "razon_fallo": current.get("FailureReason"),
    }


def _model_error_response(exc: ClientError) -> dict | None:
    """Recupera un error HTTP 4xx devuelto por nuestro contenedor tras el proxy de SageMaker.

    Boto3 eleva los errores del modelo como ModelError (HTTP 424), pero SageMaker
    conserva el estado original en OriginalStatusCode y el texto en OriginalMessage.
    Algunos mensajes solo llegan incrustados en Error.Message; se admite ese caso.
    No ocultamos errores 5xx de inferencia ni fallos de infraestructura.
    """
    response = exc.response
    if response.get("Error", {}).get("Code") != "ModelError":
        return None

    original = response.get("OriginalMessage") or response.get("Error", {}).get("Message", "")
    code = response.get("OriginalStatusCode")
    if code is None:
        import re

        match = re.search(r"Received client error \((\d{3})\) from model", str(original))
        if match:
            code = int(match.group(1))
    try:
        code = int(code)
    except (TypeError, ValueError):
        return None
    if not 400 <= code < 500:
        return None

    # En el SDK, OriginalMessage suele ser JSON puro; en algunos casos el texto
    # de Error.Message incluye el JSON entre el mensaje de AWS y una URL.
    raw = str(original)
    decoder = json.JSONDecoder()
    for i, char in enumerate(raw):
        if char == "{":
            try:
                detail, _ = decoder.raw_decode(raw[i:])
            except json.JSONDecodeError:
                continue
            if isinstance(detail, dict) and "error" in detail and "detalle" in detail:
                return {"http_status": code, "prediccion": detail}

    return {"http_status": code, "prediccion": {"error": "error_validacion", "detalle": ["El modelo rechazó la solicitud; consulte CloudWatch."]}}


def invoke(sm, runtime, file: str):
    current = status(sm)
    if current["status"] != "InService":
        raise RuntimeError(f"El endpoint no está listo: {current['status']}")
    data = Path(file).read_bytes()
    payload = json.loads(data)
    if not isinstance(payload, dict):
        raise ValueError("La solicitud JSON debe ser un objeto")
    try:
        response = runtime.invoke_endpoint(
            EndpointName=ENDPOINT, ContentType="application/json", Accept="application/json", Body=data
        )
    except ClientError as exc:
        result = _model_error_response(exc)
        if result is not None:
            return result
        raise
    body = response["Body"].read().decode("utf-8")
    return {"http_status": response["ResponseMetadata"]["HTTPStatusCode"], "prediccion": json.loads(body)}


def delete(sm, confirmation: str):
    if confirmation != ENDPOINT:
        raise ValueError(f"Para borrar, use --confirm {ENDPOINT}")
    current = status(sm)
    if current["status"] == "NotFound":
        return {"endpoint": ENDPOINT, "status": "NotFound", "nota": "No había un endpoint que eliminar"}
    if current["configuracion"] != CONFIG:
        raise RuntimeError("El endpoint usa otra configuración; no se eliminará sin revisión manual")
    sm.delete_endpoint(EndpointName=ENDPOINT)
    return {
        "endpoint": ENDPOINT,
        "status": "Deleting",
        "nota": f"La eliminación es asíncrona. Compruebe status; luego puede borrar EndpointConfig {CONFIG} por separado",
    }


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", help="Muestra recursos y configuración sin modificar AWS")
    sub.add_parser("deploy", help="Crea EndpointConfig y endpoint; genera costos")
    sub.add_parser("status", help="Consulta el endpoint, sin modificar AWS")
    inv = sub.add_parser("invoke", help="Envía un JSON al endpoint activo")
    inv.add_argument("--file", default="examples/request.json")
    rem = sub.add_parser("delete", help="Elimina el endpoint, requiere confirmación explícita")
    rem.add_argument("--confirm", required=True)
    args = parser.parse_args(argv)
    sm, runtime = _clients()
    if args.cmd == "plan":
        output = plan(sm)
    elif args.cmd == "deploy":
        output = deploy(sm)
    elif args.cmd == "status":
        output = status(sm)
    elif args.cmd == "invoke":
        output = invoke(sm, runtime, args.file)
    else:
        output = delete(sm, args.confirm)
    print(json.dumps(output, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
