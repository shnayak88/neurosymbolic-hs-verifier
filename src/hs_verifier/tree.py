"""Load and validate an illustrative HS-code hierarchy."""

from pathlib import Path
from typing import Any

import yaml

LEVELS = (2, 4, 6, 8, 10)


class CodeTree:
    def __init__(self, nodes: list[dict[str, Any]]) -> None:
        self.codes: set[str] = set()
        self._add_nodes(nodes, parent="", depth=0)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CodeTree":
        with Path(path).open(encoding="utf-8") as source:
            data = yaml.safe_load(source)
        return cls(data["hierarchy"])

    def _add_nodes(self, nodes: list[dict[str, Any]], parent: str, depth: int) -> None:
        if depth >= len(LEVELS):
            raise ValueError("Hierarchy cannot extend beyond 10 digits")
        for node in nodes:
            code = node["code"]
            if (
                not isinstance(code, str)
                or not code.isascii()
                or not code.isdigit()
                or len(code) != LEVELS[depth]
                or not code.startswith(parent)
                or code in self.codes
            ):
                raise ValueError(f"Invalid hierarchy code: {code!r}")
            self.codes.add(code)
            children = node.get("children", [])
            if children:
                self._add_nodes(children, parent=code, depth=depth + 1)

    def contains(self, code: str) -> bool:
        return isinstance(code, str) and code in self.codes