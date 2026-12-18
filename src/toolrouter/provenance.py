"""Procedencia de los valores de los parámetros (el rho_t(s) del diseño de la arquitectura).

Vive en su propio módulo para que ``contracts`` y ``memory`` puedan usarla sin importarse entre sí.
"""
PROV_MESSAGE = "message"
PROV_ANSWER = "answer"
PROV_MEMORY = "memory"
PROV_DEFAULT = "default"
PROVENANCES = (PROV_MESSAGE, PROV_ANSWER, PROV_MEMORY, PROV_DEFAULT)
"""Procedencia de cada valor de ``Result.args`` (el rho_t(s) del diseño de la arquitectura):
    "message" : lo dijo el usuario en el mensaje actual.
    "answer"  : lo dijo el usuario como respuesta a una pregunta del sistema (solo aparece cuando
                hay diálogo de varios turnos; ver el parámetro ``sources`` de ``BusinessLogic.finalize``).
    "memory"  : lo aportó la memoria del usuario (``Param.memory_key``).
    "default" : es el valor por defecto del esquema (``Param.default``).
"""
