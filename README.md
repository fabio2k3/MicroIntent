# MicroIntent

Proyecto de Machine Learning sobre **detección de intenciones y extracción de parámetros para el uso de herramientas (tool calling)** con modelos pequeños.

## De qué va

Dado un conjunto cerrado y conocido de herramientas, cada una con su descripción y sus parámetros (tipo y obligatoriedad), se busca un modelo que, a partir de una consulta en lenguaje natural, haga tres cosas:

1. **Detectar la intención:** elegir la herramienta correcta, o reconocer que ninguna aplica (OOS).
2. **Extraer los parámetros:** completar los valores que la consulta menciona y validarlos contra el esquema.
3. **Pedir lo que falta:** si faltan parámetros obligatorios, identificarlos y preguntárselos al usuario en lugar de inventarlos (usando antes los datos que ya se tienen almacenados del usuario).

La salida es siempre una llamada estructurada `(herramienta, argumentos)`, `(herramienta, parámetros faltantes)` o ninguna herramienta. El sistema **no ejecuta** la operación, solo la prepara.

## Objetivo

Implementar y comparar varias metodologías (clasificadores ligeros como SetFit y BERT, routers por embeddings, extractores como GLiNER, SLM con LoRA o destilados, cascadas por incertidumbre, etc.) para quedarse con la que dé el mejor equilibrio **costo-precisión**. Todas las técnicas se evalúan bajo las mismas interfaces y el misma lógica de negocio, de modo que las diferencias se deban al modelo y no a la lógica que lo rodea.

## Arquitectura

El sistema se organiza como un diálogo orientado a tareas:

```
mensaje → NLU → DST → política → NLG → respuesta
          (1+2)  ↑        ↑
              estado   lógica de negocio + memoria del usuario
```

| Componente | Qué hace | Módulo |
|---|---|---|
| NLU | Interpreta **un** mensaje: herramienta (etapa 1) y valores (etapa 2). No ve memoria ni historial. | `nlu.py`, `interfaces.py` |
| DST | Mantiene el estado entre turnos, interpreta respuestas cortas y correcciones. | `dst.py`, `state.py`, `replies.py` |
| Lógica de negocio | Normaliza, valida, completa desde memoria o defecto y calcula lo que falta. | `business.py` |
| Política | Elige la acción: preguntar, confirmar, ejecutar, rechazar o cancelar. | `policy.py` |
| NLG | Redacta la respuesta con plantillas. | `nlg.py` |
| Memoria | Perfil del usuario; solo se actualiza con datos confirmados al ejecutar. | `memory.py` |

`Pipeline` (una sola pasada: NLU + lógica de negocio) sirve para comparar las técnicas de las etapas 1 y 2; `DialogueSystem` monta el diálogo completo sobre esa misma NLU. La evaluación multi-turno está en `eval/dialogue_runner.py` y la prueba manual por consola en `scripts/chat.py`.
