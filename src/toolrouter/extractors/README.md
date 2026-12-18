# Extractors (etapa 2: extraer los parámetros)

Un **extractor** recibe una consulta y una herramienta **ya elegida** y devuelve los valores de sus parámetros tal como aparecen en el mensaje. No decide la herramienta (eso es el decider, ver `../deciders/README.md`) ni normaliza, valida, completa desde la memoria ni pregunta lo que falta: todo eso lo hace la lógica de negocio (`business.py`), igual para todas las técnicas.

Esta guía explica, paso a paso, cómo escribir un extractor nuevo, registrarlo, ponerlo en una config y evaluarlo.

---

## 1. El contrato

Todo extractor hereda de `Extractor` (`interfaces.py`) e implementa:

```python
def extract(self, query: str, tool: Tool, ctx: Context) -> Extraction
```

Y puede sobrescribir (todos opcionales):

| Método | Para qué |
|---|---|
| `fit(train, catalog, dev=None)` | Entrenar y/o calibrar. Si la técnica es zero-shot, no lo sobrescribas. |
| `cost_info()` | Reportar lo que sabes de su costo (parámetros, dispositivo...). |
| `extract_batch(queries, tools, ctxs=None)` | Versión por lotes. Por defecto llama a `extract` en bucle. |

### Qué recibes: `tool`

Un `Tool` con sus `params`. De cada `Param` te interesan: `name`, `type` (`string`, `integer`, `number` o `enum`), `description`, `required`, y para `enum`: `enum` y `synonyms`. `tool.json_schema()` te da la herramienta en formato function-calling, útil para prompts de SLM o para derivar una gramática.

### Qué devuelves: `Extraction`

| Campo | Significado |
|---|---|
| `values` | `{parámetro: valor_crudo}`. **Lo único obligatorio.** |
| `confidences` | `{parámetro: confianza}` (opcional). Mayor = más seguro. |
| `spans` | `{parámetro: (inicio, fin)}` posición del valor en la consulta, si tu técnica extrae fragmentos (opcional). |
| `references` | `{parámetro: expresión}` si el usuario no da el valor sino que se refiere a algo guardado ("lo de siempre"). Solo detéctalo; resolverlo es trabajo de `BusinessLogic`. (opcional) |
| `meta` | Datos libres para depurar. |

### Reglas que no se rompen

1. **Valores crudos.** Devuelve lo que dice el texto (`"500"`, `"mil pesos"`), no lo normalices ni lo conviertas: la lógica de negocio lo hace. Para `enum` puedes devolver la forma que aparece (un sinónimo) o el valor canónico.
2. **No inventes.** Si un parámetro no está en el mensaje, **no lo incluyas** en `values` (ni `None` ni `""`). Un valor inventado cuenta como error grave: la métrica `invented_rate` mide una parte de eso (valores válidos dados a slots que debían quedar pendientes).
3. **No uses la memoria ni los valores por defecto.** Completar desde el perfil o del esquema no es tu trabajo. `ctx` llega siempre vacío: el extractor interpreta solo el mensaje.
4. **Solo parámetros de `tool`.** Los nombres que no pertenecen a la herramienta se descartan.
5. **Debe tolerar mensajes cortos.** Después de una pregunta del sistema ("¿desde qué cuenta?"), el DST te llama con la herramienta de la tarea abierta y la respuesta del usuario, que puede ser solo `"la dos"` o `"500"`. Extrae lo que haya y nada más.
6. **Debe funcionar sin `fit`** si la técnica es zero-shot (el runner admite `--no-fit`).
7. **Los parámetros del constructor deben ser tipos JSON**, para poder ponerlos en la config. Los modelos pesados se crean dentro de `fit`/`extract`, no se pasan.

---

## 2. Paso a paso

### Paso 1: crea el archivo

`src/toolrouter/extractors/<nombre>.py`. Ejemplo completo y funcional (`rules.py`):

```python
from __future__ import annotations

import re

from ..contracts import Context, Extraction
from ..interfaces import Extractor
from ..registry import register
from ..schema import Tool
from ..text import norm_text


@register("extractor", "rules")          # <- el nombre con el que se usará en las configs
class RulesExtractor(Extractor):
    """Enum: busca el valor o sus sinónimos en el texto. Numérico: toma el primer número."""

    def extract(self, query: str, tool: Tool, ctx: Context) -> Extraction:
        values, spans = {}, {}
        for p in tool.params:
            if p.type == "enum":
                for canon in p.enum:
                    for form in [canon, *p.synonyms.get(canon, [])]:
                        m = re.search(rf"\b{re.escape(norm_text(form))}\b", norm_text(query))
                        if m:
                            values[p.name] = form        # valor CRUDO: la lógica de negocio lo normaliza
                            break
                    if p.name in values:
                        break
            elif p.type in ("number", "integer"):
                m = re.search(r"\d[\d.,]*", query)
                if m:
                    values[p.name] = m.group(0).rstrip(".,")
                    spans[p.name] = (m.start(), m.start() + len(values[p.name]))
        return Extraction(values=values, spans=spans)    # lo que no se encontró NO aparece

    def cost_info(self):
        return {"params": 0, "device": "cpu", "trainable": False}
```

Qué datos tienes en `fit` (si tu técnica se entrena): `train` y `dev` son listas de `Example`. Para un extractor importan:

- `e.query` y `e.tool`: usa solo los ejemplos de la herramienta que te interesa (`e.tool is not None`; los OOS no tienen slots).
- `e.slots`: `{parámetro: valor}` **normalizado** (por ejemplo `500`), no el texto literal.
- `e.spans`: `{parámetro: [inicio, fin]}` del valor dentro de `e.query`. Si entrenas por fragmentos, el texto crudo es `e.query[inicio:fin]`.

### Paso 2: regístralo

El registro ocurre al **importar** el módulo. Agrega una línea en `extractors/__init__.py`:

```python
from . import null_extractor  # noqa: F401
from . import rules           # noqa: F401   <- nueva
```

Si el nombre ya existe, `register` lanza `ValueError`.

### Paso 3: dependencias pesadas

Si la técnica usa `gliner`, `transformers`, `torch`, `peft`, etc.:

- **Impórtalas dentro de la clase** (en `__init__`, `fit` o `extract`), nunca arriba del archivo. Así `import toolrouter` sigue funcionando sin instalarlas.
- Ya están en el extra `ml` de `pyproject.toml`: `pip install -e ".[ml]"`. Si necesitas otra, agrégala ahí.
- Carga el modelo una sola vez, no en cada consulta.
- Si usas un SLM generativo, valida su salida (JSON bien formado, solo parámetros de `tool`) y descarta lo que no cumpla en vez de propagar basura.

### Paso 4: pruébalo en 10 segundos

Desde la raíz del repo, con el paquete instalado (`pip install -e ".[dev]"`):

```python
import toolrouter
from toolrouter import registry, Context, Param, Tool, ToolCatalog

cat = ToolCatalog([Tool("tool_a", "enviar dinero a alguien", [
    Param("amount", "number", "cantidad"),
    Param("kind", "enum", "tipo", enum=("uno", "dos"), synonyms={"uno": ["primero"]})])])
e = registry.build("extractor", "rules")
print(e.extract("enviar 500 primero", cat.get("tool_a"), Context()))
# Extraction(values={'amount': '500', 'kind': 'primero'}, spans={'amount': (7, 10)}, ...)
print(e.extract("hola", cat.get("tool_a"), Context()).values)    # {}  (no inventa)
```

Y deja una prueba en `tests/` con un catálogo de juguete (mira `tests/toys.py` y `tests/test_dialogue.py` como modelo): que extraiga lo que está, que **no** devuelva claves de lo que no está, y que tolere respuestas cortas.

### Paso 5: ponlo en una config

Un pipeline necesita decider **y** extractor. Para evaluar solo tu extractor, acompáñalo del decider `lexical`. Crea, por ejemplo, `configs/mi_extractor.json`:

```json
{
  "pipelines": [
    {"name": "lexical+rules", "decider": "lexical", "extractor": "rules"}
  ]
}
```

Un extractor se puede **anidar** dentro de otro con el mismo formato. El híbrido usa uno barato y llama a uno caro solo si quedan obligatorios sin valor:

```json
{"name": "lexical+hybrid(rules,mi_slm)",
 "decider": "lexical",
 "extractor": {"name": "hybrid",
               "kwargs": {"primary": {"name": "rules"},
                          "fallback": {"name": "mi_slm"}}}}
```

### Paso 6: evalúalo

```bash
python -m toolrouter.eval.runner --data <carpeta_del_dominio> \
    --config configs/mi_extractor.json --split test_iid --only "lexical+rules"
```

Se escribe `results/lexical+rules__test_iid__s0.json`. Mira el bloque **`"extractor"`**: se evalúa **aislado, con la herramienta correcta (gold)**, de modo que el error del decider no lo contamina.

| Métrica | Qué mide |
|---|---|
| `precision`, `recall`, `f1` | Por par (parámetro, valor), comparando tras normalizar. |
| `slot_exact_match` | Consultas donde todos los slots coinciden. |
| `per_slot` | Lo mismo desglosado por parámetro: dónde falla. |
| `latency` (`p50_ms`, `p95_ms`) | Costo en tiempo por consulta. |

Además, el bloque **`"pipeline"`** mide `invented_rate` y la precisión de los faltantes (`missing`), que penalizan al extractor que inventa valores en vez de dejarlos pendientes.

Opciones útiles del runner:

- `--no-fit`: evalúa sin entrenar (para zero-shot).
- `--k-per-class 8 --seed 1`: entrena con pocos ejemplos por herramienta.
- `--split test_ood`: formulaciones que no se vieron en entrenamiento.

Para comparar varios y quedarte con el de mejor costo-precisión, usa el frente de Pareto (`python -m toolrouter.eval.pareto results/*.json`), comparando los extractores con el mismo decider de acompañamiento.

---

## 3. Errores frecuentes

| Síntoma | Causa probable |
|---|---|
| `KeyError: extractor 'x' no existe` | Falta el `import` en `extractors/__init__.py`, o el nombre del `@register` no coincide con el de la config. |
| `ValueError: extractor 'x' ya registrado` | Dos clases con el mismo nombre. |
| `precision` baja y `invented_rate` alto | Estás devolviendo valores por defecto o adivinados. Si no está en el texto, no lo incluyas. |
| Un valor correcto cuenta como error | Devolviste el valor ya convertido de forma distinta a la del esquema, o con texto de más (`"500 pesos por favor"`). Devuelve el fragmento exacto del valor. |
| `recall` baja solo en `per_slot` de un parámetro | El patrón o el prompt no cubre ese tipo (`enum` con sinónimos, números con separadores...). |
| Falla con respuestas de una palabra | Tu extractor asume una frase completa. Pruébalo con `"500"` o `"la dos"`. |
| La config falla al construir | Un parámetro del constructor no es JSON, o el `kwargs` tiene un nombre que el constructor no acepta. |

---

## 4. Si un solo modelo hace las dos etapas

Si tu modelo decide la herramienta **y** extrae los argumentos en una sola pasada (por ejemplo un SLM con LoRA), no es un extractor: implementa `JointModel` (`interfaces.py`) y regístralo con `@register("joint", "nombre")`. Debe aceptar `force_tool` en `predict` para poder evaluar la etapa 2 con la herramienta gold. En la config va como `{"name": "mi_pipeline", "joint": "nombre"}`.
