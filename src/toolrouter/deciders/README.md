# Deciders (etapa 1: detectar la herramienta)

Un **decider** recibe una consulta y responde qué herramienta del catálogo pide el usuario, o `None` si ninguna aplica (OOS). No extrae argumentos: eso lo hace un extractor (ver `../extractors/README.md`).

Esta guía explica, paso a paso, cómo escribir un decider nuevo, registrarlo, ponerlo en una config y evaluarlo.

---

## 1. El contrato

Todo decider hereda de `Decider` (`interfaces.py`) e implementa:

```python
def decide(self, query: str, catalog: ToolCatalog, ctx: Context) -> Decision
```

Y puede sobrescribir (todos opcionales):

| Método | Para qué |
|---|---|
| `fit(train, catalog, dev=None)` | Entrenar y/o calibrar. Si la técnica es zero-shot, no lo sobrescribas. |
| `cost_info()` | Reportar lo que sabes de su costo (parámetros, dispositivo...). |
| `decide_batch(queries, catalog, ctxs=None)` | Versión por lotes. Por defecto llama a `decide` en bucle. |

### Qué devuelve: `Decision`

| Campo | Significado |
|---|---|
| `tool` | Nombre de la herramienta elegida, o `None` si es OOS. Debe existir en el catálogo; si no, la NLU lo trata como OOS. |
| `confidence` | Qué tan seguro está el decider, en el rango que quieras, pero **mayor = más seguro**. Lo usa la cascada (`cascade`) para decidir si escala a un modelo más caro. |
| `scores` | `{herramienta: puntaje}` para todas las herramientas (opcional, pero **recomendado**: sin él no se mide `recall@3`). |
| `meta` | Datos libres para depurar. No afectan al resultado. |

### Reglas que no se rompen

1. **No uses `ctx`.** La NLU siempre pasa un `Context()` vacío: el decider interpreta solo el mensaje, no ve memoria ni historial. El argumento existe por compatibilidad de firma.
2. **Decide solo la herramienta.** No devuelvas argumentos, no normalices valores.
3. **OOS = `Decision(None, ...)`.** Un decider sin mecanismo de rechazo (umbral, clase OOS entrenada...) acepta todo y rompe las métricas de OOS.
4. **Debe funcionar sin `fit`** si la técnica es zero-shot (el runner admite `--no-fit`).
5. **Los parámetros del constructor deben ser tipos JSON** (números, textos, booleanos, listas, dicts). Así se pueden poner en la config. Los objetos pesados se crean dentro de `fit`/`decide`, no se pasan.
6. **Sé reproducible.** Si hay azar, expón un `seed` como parámetro.
7. **No guardes estado entre consultas** que cambie el resultado (excepto contadores de costo, como hace la cascada).

---

## 2. Paso a paso

### Paso 1: crea el archivo

`src/toolrouter/deciders/<nombre>.py`. Ejemplo completo y funcional (`overlap.py`):

```python
from __future__ import annotations

from typing import Dict, Optional, Sequence

from ..contracts import Context, Decision, Example
from ..interfaces import Decider
from ..registry import register
from ..schema import ToolCatalog
from ..text import tokenize


@register("decider", "overlap")          # <- el nombre con el que se usará en las configs
class OverlapDecider(Decider):
    """Cuenta cuántas palabras de la descripción de cada herramienta aparecen en la consulta."""

    def __init__(self, threshold: float = 0.2) -> None:
        self.threshold = threshold        # solo tipos JSON: así se puede poner en la config
        self._words: Dict[str, set] = {}

    def fit(self, train: Sequence[Example], catalog: ToolCatalog,
            dev: Optional[Sequence[Example]] = None) -> None:
        # Opcional. Aquí se entrena y/o se calibra el umbral de OOS con ``dev``.
        self._index(catalog)

    def _index(self, catalog: ToolCatalog) -> None:
        self._words = {t.name: set(tokenize(t.name + " " + t.description)) for t in catalog}

    def decide(self, query: str, catalog: ToolCatalog, ctx: Context) -> Decision:
        if not self._words:               # funciona también sin fit (zero-shot)
            self._index(catalog)
        q = set(tokenize(query))
        scores = {name: len(q & w) / (len(w) or 1) for name, w in self._words.items()}
        best = max(scores, key=scores.get)
        tool = best if scores[best] >= self.threshold else None     # None = OOS
        return Decision(tool, confidence=scores[best], scores=scores)

    def cost_info(self):
        return {"params": 0, "device": "cpu", "trainable": False}
```

Qué datos tienes en `fit`: `train` y `dev` son listas de `Example`. Para un decider importan `e.query` y `e.tool` (`None` = consulta OOS). `catalog` te da las descripciones (`t.description`) y los ejemplos semilla (`t.examples`) de cada herramienta, útiles para técnicas zero-shot o como datos extra.

### Paso 2: regístralo

El registro ocurre al **importar** el módulo. Agrega una línea en `deciders/__init__.py`:

```python
from . import lexical  # noqa: F401
from . import overlap  # noqa: F401   <- nueva
```

Si el nombre ya existe, `register` lanza `ValueError` (no se pueden repetir nombres).

### Paso 3: dependencias pesadas

Si la técnica usa `torch`, `transformers`, `sentence-transformers`, `setfit`, etc.:

- **Impórtalas dentro de la clase** (en `__init__`, `fit` o `decide`), nunca arriba del archivo. Así `import toolrouter` sigue funcionando sin instalarlas.
- Ya están en el extra `ml` de `pyproject.toml`: `pip install -e ".[ml]"`. Si necesitas otra, agrégala ahí.
- Carga el modelo una sola vez (en `fit` o en la primera llamada a `decide`), no en cada consulta.

### Paso 4: pruébalo en 10 segundos

Desde la raíz del repo, con el paquete instalado (`pip install -e ".[dev]"`):

```python
import toolrouter
from toolrouter import registry, Context, Param, Tool, ToolCatalog

cat = ToolCatalog([Tool("tool_a", "enviar dinero a alguien", [Param("amount", "number", "cantidad")]),
                   Tool("tool_b", "consultar el saldo", [])])
d = registry.build("decider", "overlap", threshold=0.2)
print(d.decide("quiero enviar 500 de dinero", cat, Context()))   # Decision(tool='tool_a', ...)
print(d.decide("xyz", cat, Context()).tool)                       # None (OOS)
```

Y deja una prueba en `tests/` con un catálogo de juguete (mira `tests/toys.py` y `tests/test_core.py` como modelo): que devuelva una herramienta del catálogo, que `None` sea posible, y que funcione sin `fit`.

### Paso 5: ponlo en una config

Un pipeline necesita decider **y** extractor. Para evaluar solo tu decider, acompáñalo del extractor vacío `null`. Crea, por ejemplo, `configs/mi_decider.json`:

```json
{
  "pipelines": [
    {"name": "overlap+null", "decider": "overlap", "extractor": "null"},
    {"name": "overlap(0.4)+null",
     "decider": {"name": "overlap", "kwargs": {"threshold": 0.4}}, "extractor": "null"}
  ]
}
```

Un decider se puede **anidar** dentro de otro con el mismo formato (por ejemplo, la cascada):

```json
{"name": "cascade(overlap,lexical)+null",
 "decider": {"name": "cascade",
             "kwargs": {"primary": {"name": "overlap"},
                        "fallback": {"name": "lexical"},
                        "threshold": 0.5}},
 "extractor": "null"}
```

### Paso 6: evalúalo

```bash
python -m toolrouter.eval.runner --data <carpeta_del_dominio> \
    --config configs/mi_decider.json --split test_iid --only "overlap+null"
```

Se escribe `results/overlap+null__test_iid__s0.json`. Mira el bloque **`"decider"`** (el resto pertenece al extractor `null` y no importa):

| Métrica | Qué mide |
|---|---|
| `accuracy`, `macro_f1` | Acierto global y promedio por clase. |
| `oos_false_accept` | OOS que el decider dejó pasar como herramienta. |
| `oos_false_reject` | Consultas válidas que rechazó como OOS. |
| `recall_at_3` | Si la herramienta correcta está entre las 3 primeras de `scores` (necesita `scores`). |
| `latency` (`p50_ms`, `p95_ms`) | Costo en tiempo por consulta. |

Opciones útiles del runner:

- `--no-fit`: evalúa sin entrenar (para zero-shot).
- `--k-per-class 8 --seed 1`: entrena con solo 8 ejemplos por clase (curva de aprendizaje; repite con varias semillas).
- `--split test_ood`: formulaciones que no se vieron en entrenamiento.

Para comparar varios y quedarte con el de mejor costo-precisión, usa el frente de Pareto (`python -m toolrouter.eval.pareto results/*.json`). Ojo: esa comparación usa el pipeline completo; para ordenar solo deciders, compáralos con el mismo extractor de acompañamiento.

---

## 3. Errores frecuentes

| Síntoma | Causa probable |
|---|---|
| `KeyError: decider 'x' no existe` | Falta el `import` en `deciders/__init__.py`, o el nombre del `@register` no coincide con el de la config. |
| `ValueError: decider 'x' ya registrado` | Dos clases con el mismo nombre. |
| `oos_false_accept` altísimo | El decider nunca devuelve `None`: añade un umbral calibrado con `dev` o entrena una clase OOS. |
| `recall_at_3` es `null` | No devuelves `scores`. |
| La config falla al construir | Un parámetro del constructor no es JSON, o el `kwargs` tiene un nombre que el constructor no acepta. |
| `import toolrouter` falla sin GPU o sin `torch` | Importaste una librería pesada arriba del archivo en vez de dentro de la clase. |

---

## 4. Si un solo modelo hace las dos etapas

Si tu modelo decide la herramienta **y** extrae los argumentos en una sola pasada (por ejemplo un SLM con LoRA), no es un decider: implementa `JointModel` (`interfaces.py`) y regístralo con `@register("joint", "nombre")`. En la config va como `{"name": "mi_pipeline", "joint": "nombre"}`. Los joints se evalúan por etapas con los adaptadores `as_decider()` y `as_extractor()`.
