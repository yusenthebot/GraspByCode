"""Rebuild the released controller from the readable body and hand-golfed search."""

import ast
from pathlib import Path

import python_minifier

HERE = Path(__file__).resolve().parent
# Only private methods and fields of the controller. Never shorten the simulator API.
PRIVATE = [
    "fk",
    "ik",
    "seeds",
    "follow",
    "safe",
    "pose",
    "clear_fingers",
    "sweep",
    "delivery",
    "hold",
    "move",
    "separate",
    "pick",
    "width",
    "state",
    "io",
    "lo",
    "hi",
    "jp",
    "jr",
    "packet",
]
SHORT = dict(zip(PRIVATE, "ABCDEFGHIJKLMNOPQRSTUVWXYZ"))


def compact(source: str) -> bytes:
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr in SHORT:
            node.attr = SHORT[node.attr]
        if isinstance(node, ast.FunctionDef):
            node.name = SHORT.get(node.name, node.name)
            # Keep kwargs valid on the handful of functions with named call sites.
            if not node.args.kwonlyargs and node.name not in (
                "clear",
                SHORT["ik"],
                SHORT["move"],
                "scan",
            ):
                node.args.posonlyargs = node.args.args
                node.args.args = []
    data = (
        python_minifier.minify(
            ast.unparse(tree),
            remove_literal_statements=True,
            prefer_single_line=True,
            rename_globals=True,
            preserve_globals=["clear", "DEPTH_ONLY"],
        )
        + "\n"
    )
    compile(data, "one.py", "exec")
    return data.encode()


def build() -> bytes:
    """Use the handwritten kernel for the search and minify the remaining controller."""
    src = (HERE / "one_readable.py").read_text()
    kernel = (HERE / "one_kernel.py").read_text()
    score = kernel.splitlines()[1]
    if not score.startswith("s=lambda ") or "=-s(n,D)" not in kernel:
        raise ValueError("Expected the standalone two-finger scorer")
    body = kernel[kernel.index("def G(") :]
    body = body.replace("def G(", "def candidates(").replace("N.", "np.")
    body = body.replace("=-s(n,D)", "=-_global_score(n,D)")
    code = compact(
        src[: src.index("def candidates(")]
        + body
        + "\n"
        + src[src.index("def plan(") :]
    ).decode()
    # Keep the scoring expression exactly as shown in the film. Check the
    # one-letter name is still free after minification before binding it.
    tree = ast.parse(code)
    uses = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and node.id == "_global_score"
    ]
    if len(uses) != 1 or "_global_score(" not in code:
        raise ValueError("Could not locate the scoring call")
    caller = next(fn for fn in tree.body if uses[0] in ast.walk(fn))
    names = {node.id for node in ast.walk(caller) if isinstance(node, ast.Name)}
    names.update(node.arg for node in ast.walk(caller) if isinstance(node, ast.arg))
    names.update(
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.ClassDef))
    )
    names.update(
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    )
    names.update(
        node.asname or node.name
        for node in ast.walk(tree)
        if isinstance(node, ast.alias)
    )
    if "s" in names:
        raise ValueError("The minifier has already allocated the score name")
    result = code.replace("_global_score(", "s(") + score + "\n"
    compile(result, "one.py", "exec")
    return result.encode()


if __name__ == "__main__":
    result = build()
    if result != (HERE / "one.py").read_bytes():
        raise SystemExit("Source differs from the published controller.")
    print(f"Verified {len(result):,} bytes of Python.")
