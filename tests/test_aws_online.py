"""Pruebas sin conexiones ni cambios reales en AWS para R8."""
import io
import json
from unittest.mock import Mock

import pytest
from botocore.exceptions import ClientError

from bank_attrition import aws_online


@pytest.fixture
def sm():
    client = Mock()
    client.describe_model.return_value = {
        "PrimaryContainer": {"Image": "654654589924.dkr.ecr.us-east-1.amazonaws.com/equipo1-bank-attrition@sha256:abc"},
        "ExecutionRoleArn": "arn:aws:iam::654654589924:role/equipo1-sagemaker-execution-role",
    }
    return client


def test_expected_serverless_variant():
    variant = aws_online._expected_variant()
    assert variant["ModelName"] == aws_online.MODEL
    assert variant["ServerlessConfig"] == {"MemorySizeInMB": 3072, "MaxConcurrency": 1}


def test_plan_is_read_only(monkeypatch, sm):
    monkeypatch.setattr(aws_online, "_describe_or_none", lambda client, method, key, name: (
        sm.describe_model() if method == "describe_model" else None
    ))
    result = aws_online.plan(sm)
    assert result["endpoint_existente"] is None
    sm.create_endpoint.assert_not_called()
    sm.create_endpoint_config.assert_not_called()


def test_delete_requires_exact_confirmation(sm):
    with pytest.raises(ValueError, match="--confirm"):
        aws_online.delete(sm, "wrong-name")
    sm.delete_endpoint.assert_not_called()


def test_deploy_never_overwrites_existing_endpoint(monkeypatch, sm):
    monkeypatch.setattr(aws_online, "plan", lambda _: {"endpoint_existente": "InService"})
    with pytest.raises(RuntimeError, match="ya existe"):
        aws_online.deploy(sm)
    sm.create_endpoint.assert_not_called()


def test_invoke_returns_successful_prediction(tmp_path, monkeypatch, sm):
    monkeypatch.setattr(aws_online, "status", lambda _: {"status": "InService"})
    request = tmp_path / "request.json"
    request.write_text('{"features": {}}', encoding="utf-8")
    runtime = Mock()
    runtime.invoke_endpoint.return_value = {
        "Body": io.BytesIO(b'{"probabilidad_fuga":0.21}'),
        "ResponseMetadata": {"HTTPStatusCode": 200},
    }
    result = aws_online.invoke(sm, runtime, str(request))
    assert result["http_status"] == 200
    assert result["prediccion"]["probabilidad_fuga"] == 0.21


def test_invoke_returns_validation_error_without_traceback(tmp_path, monkeypatch, sm):
    monkeypatch.setattr(aws_online, "status", lambda _: {"status": "InService"})
    request = tmp_path / "request_invalido.json"
    request.write_text('{"features": {}}', encoding="utf-8")
    expected = {"error": "entrada_invalida", "detalle": ["falta EDAD", "ANTIGUEDAD debe ser numerica"]}
    runtime = Mock()
    runtime.invoke_endpoint.side_effect = ClientError({
        "Error": {"Code": "ModelError", "Message": "Model returned a client error"},
        "OriginalStatusCode": 422,
        "OriginalMessage": json.dumps(expected),
        "ResponseMetadata": {"HTTPStatusCode": 424},
    }, "InvokeEndpoint")
    result = aws_online.invoke(sm, runtime, str(request))
    assert result == {"http_status": 422, "prediccion": expected}


def test_invoke_recovers_embedded_model_error(tmp_path, monkeypatch, sm):
    monkeypatch.setattr(aws_online, "status", lambda _: {"status": "InService"})
    request = tmp_path / "request_invalido.json"
    request.write_text('{"features": {}}', encoding="utf-8")
    expected = {"error": "entrada_invalida", "detalle": ["falta EDAD"]}
    runtime = Mock()
    runtime.invoke_endpoint.side_effect = ClientError({
        "Error": {"Code": "ModelError", "Message": f'Received client error (422) from model with message "{json.dumps(expected)}". See CloudWatch'},
        "ResponseMetadata": {"HTTPStatusCode": 424},
    }, "InvokeEndpoint")
    result = aws_online.invoke(sm, runtime, str(request))
    assert result == {"http_status": 422, "prediccion": expected}


def test_invoke_does_not_hide_server_errors(tmp_path, monkeypatch, sm):
    monkeypatch.setattr(aws_online, "status", lambda _: {"status": "InService"})
    request = tmp_path / "request.json"
    request.write_text('{"features": {}}', encoding="utf-8")
    runtime = Mock()
    runtime.invoke_endpoint.side_effect = ClientError({
        "Error": {"Code": "ModelError", "Message": "Internal error"},
        "OriginalStatusCode": 500,
        "OriginalMessage": '{"error":"error_interno","detalle":"internal"}',
        "ResponseMetadata": {"HTTPStatusCode": 424},
    }, "InvokeEndpoint")
    with pytest.raises(ClientError):
        aws_online.invoke(sm, runtime, str(request))


def test_version_plan_does_not_write(monkeypatch, sm):
    monkeypatch.setattr(aws_online, "_describe_or_none", lambda *args: None)
    monkeypatch.setattr(aws_online, "status", lambda _: {"status": "NotFound"})
    cfg = {"model_prefix": "equipo1-bank-attrition"}
    sha = "a" * 40
    result = aws_online.version_plan(sm, "repo/equipo1-bank-attrition@sha256:abcd", sha, cfg)
    assert result["operacion"] == "crear"
    assert result["modelo"] == "equipo1-bank-attrition-aaaaaaaaaaaa"
    sm.create_model.assert_not_called()
    sm.create_endpoint_config.assert_not_called()


def test_version_deploy_does_not_change_existing_version(monkeypatch, sm):
    monkeypatch.setattr(aws_online, "version_plan", lambda *args: {
        "operacion": "sin_cambios", "configuracion": "cfg",
    })
    result = aws_online.deploy_version(sm, "image", "a" * 40, {})
    assert result["estado"] == "InService"
    sm.create_endpoint.assert_not_called()
    sm.update_endpoint.assert_not_called()


def test_version_deploy_updates_endpoint(monkeypatch, sm):
    model = "equipo1-bank-attrition-aaaaaaaaaaaa"
    monkeypatch.setattr(aws_online, "version_plan", lambda *args: {
        "operacion": "actualizar", "modelo": model, "configuracion": "online-config",
        "configuracion_existe": False,
    })
    monkeypatch.setattr("bank_attrition.aws_batch.ensure_model", lambda *args: model)
    output = aws_online.deploy_version(sm, "image", "a" * 40, {})
    assert output["estado"] == "Updating"
    sm.update_endpoint.assert_called_once_with(
        EndpointName=aws_online.ENDPOINT, EndpointConfigName="online-config"
    )
    sm.create_endpoint.assert_not_called()
    sm.create_endpoint_config.assert_called_once()


def test_version_deploy_creates_endpoint(monkeypatch, sm):
    model = "equipo1-bank-attrition-aaaaaaaaaaaa"
    monkeypatch.setattr(aws_online, "version_plan", lambda *args: {
        "operacion": "crear", "modelo": model, "configuracion": "online-config",
        "configuracion_existe": True,
    })
    monkeypatch.setattr("bank_attrition.aws_batch.ensure_model", lambda *args: model)
    output = aws_online.deploy_version(sm, "image", "a" * 40, {})
    assert output["estado"] == "Creating"
    sm.create_endpoint.assert_called_once()
    sm.update_endpoint.assert_not_called()
