"""inbetween — draft in-between frames from two key poses (ToonCrafter)."""
from ...core.registry import register
from .tool import InbetweenInput, InbetweenTool

register(InbetweenTool)

__all__ = ["InbetweenTool", "InbetweenInput"]
