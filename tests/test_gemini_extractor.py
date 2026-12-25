"""Pruebas sin red: el cliente de Gemini se reemplaza por uno falso."""
from types import SimpleNamespace

import pytest

from toolrouter.contracts import Context
from toolrouter.extractors.gemini_extractor import GeminiExtractor
from toolrouter.schema import Param, Tool

TOOL = Tool("search_flights", "Busca vuelos.", [
    Param("origin", "string", "Ciudad de salida."),
    Param("destination", "string", "Ciudad de llegada."),
    Param("passengers", "integer", "Número de pasajeros.", required=False),
])


class ApiError(Exception):
    def __init__(self, code):
        self.code = code


def make(*outputs):
    """Extractor cuyo cliente devuelve (o lanza) cada elemento de ``outputs`` en orden."""
    queue = list(outputs)

    def generate_content(**kwargs):
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(text=item, usage_metadata=None)

    ex = GeminiExtractor()
    ex._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    return ex


def run(ex):
    return ex.extract("vuelo desde Madrid", TOOL, Context())


def test_filters_unknown_and_empty_values():
    x = run(make('{"values": {"origin": "Madrid", "destination": null, "hotel": "x"}}'))
    assert x.values == {"origin": "Madrid"}


def test_references():
    x = run(make('{"values": {}, "references": {"origin": "la de siempre"}}'))
    assert x.references == {"origin": "la de siempre"}


@pytest.mark.parametrize("bad", ["no es json", "[1]", '{"values": 3}', None])
def test_bad_output_does_not_crash(bad):
    x = run(make(bad))
    assert x.values == {} and "parse_error" in x.meta


def test_retries_rate_limit(monkeypatch):
    monkeypatch.setattr("time.sleep", lambda s: None)
    assert run(make(ApiError(429), '{"values": {"origin": "Madrid"}}')).values == {"origin": "Madrid"}


def test_non_retryable_error_is_raised():
    with pytest.raises(ApiError):
        run(make(ApiError(400)))