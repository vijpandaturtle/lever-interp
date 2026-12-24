"""The package layering that keeps "write a technique once, run it on every model" true:

    core       imports nothing else from lever
    models     imports only core
    read / intervene / evaluate / stimuli / results
               never import models: a technique that reaches for one architecture's adapter
               isn't model-agnostic any more
    text       imports nothing else from lever: it runs on TransformerLens, not lever.core
    viz        imports only results: plots must work on saved results without weights
"""

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).parents[1] / "src" / "lever"
ALLOWED = {
    "core": {"core"},
    "models": {"core", "models"},
    "read": {"core", "read"},
    "intervene": {"core", "intervene", "evaluate"},
    "evaluate": {"core", "evaluate"},
    "stimuli": set(),
    "text": {"text"},
    "results": {"core"},
    "viz": {"results"},
}


def _lever_imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text())):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) else []
        out |= {n.split(".")[1] for n in names if n.startswith("lever.")}
    return out


@pytest.mark.parametrize("layer", sorted(ALLOWED))
def test_imports_respect_layering(layer):
    files = list((SRC / layer).rglob("*.py")) if (SRC / layer).is_dir() else [SRC / f"{layer}.py"]
    for f in files:
        bad = _lever_imports(f) - ALLOWED[layer]
        assert not bad, f"{f.relative_to(SRC)} imports lever.{sorted(bad)}, outside its layer"
