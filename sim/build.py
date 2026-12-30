"""Rebuild the compact Python policy from the editable version."""

import argparse
from pathlib import Path

import python_minifier

HERE = Path(__file__).resolve().parent


def compact(source: str) -> bytes:
    text = (
        python_minifier.minify(
            source,
            remove_literal_statements=True,
            prefer_single_line=True,
            convert_posargs_to_args=False,
        )
        + "\n"
    )
    compile(text, "policy.py", "exec")
    return text.encode("utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--write", action="store_true", help="Replace sim/policy.py with the new build"
    )
    args = parser.parse_args()
    out = HERE / "policy.py"
    data = compact((HERE / "readable.py").read_text(encoding="utf-8"))
    if args.write:
        out.write_bytes(data)
    if out.read_bytes() != data:
        parser.error(
            "Source and compact policy differ. Run python -m sim.build --write to rebuild."
        )
    print(f"sim/policy.py matches the readable source ({len(data):,} bytes)")


if __name__ == "__main__":
    main()
