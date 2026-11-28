"""Context assembly for generation."""

from rag_engine.context.assembly import (
    AssembledContext,
    CitedPassage,
    ContextAssembler,
    deduplicate,
    mmr,
    pack_to_budget,
)

__all__ = [
    "AssembledContext",
    "CitedPassage",
    "ContextAssembler",
    "deduplicate",
    "mmr",
    "pack_to_budget",
]
