"""Schema-constrained decoding: nodes, automaton, token lifting and sampling."""

from scratchgpt.constrain.automaton import DEAD, Automaton
from scratchgpt.constrain.decode import (
    Constraint,
    LogitSource,
    SchemaConstrainer,
    constrained_generate,
    constrained_sample,
)
from scratchgpt.constrain.schema import (
    UnsupportedSchemaError,
    compile_schema,
    dumps,
    json_equal,
    validate,
)
from scratchgpt.constrain.token_index import TokenIndex

__all__ = [
    "DEAD",
    "Automaton",
    "Constraint",
    "LogitSource",
    "SchemaConstrainer",
    "TokenIndex",
    "UnsupportedSchemaError",
    "compile_schema",
    "constrained_generate",
    "constrained_sample",
    "dumps",
    "json_equal",
    "validate",
]
