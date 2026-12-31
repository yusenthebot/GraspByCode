"""Check the two published Python files against the readable simulation controller."""

import ast
from pathlib import Path

import python_minifier

from .build_one import compact

HERE = Path(__file__).parent
SHORT = {
    "jacobian": "a",
    "clamp": "b",
    "begin_attempt": "c",
    "setpoint": "d",
    "home_angles": "e",
    "drop_target": "t",
    "arm_model": "z",
}


def build() -> tuple[bytes, bytes]:
    """Minify the full program and extract its standalone geometric search."""
    src = (HERE / "golf_readable.py").read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            node.attr = SHORT.get(node.attr, node.attr)
        if isinstance(node, ast.FunctionDef):
            node.name = SHORT.get(node.name, node.name)
    controller = compact(ast.unparse(tree))

    # Inline the two dependencies the search shares with the rest of the controller.
    search = next(
        f
        for f in tree.body
        if isinstance(f, ast.FunctionDef) and f.name == "candidates"
    )
    search.name = "G"
    body = ast.unparse(search).replace("np.", "N.").replace("use_", "N.")
    body = body.replace("perp(a)", "[-a[1],a[0]]")
    kernel = python_minifier.minify(
        "import numpy as N\n" + body,
        remove_literal_statements=True,
        prefer_single_line=True,
        rename_globals=False,
        rename_locals=False,
    )
    return controller, kernel.encode()


if __name__ == "__main__":
    for name, data in zip(("golf.py", "golf_kernel.py"), build(), strict=True):
        if (HERE / name).read_bytes() != data:
            raise SystemExit(f"Rebuild differs from {name}")
        print(f"{name} matches all {len(data):,} bytes.")
