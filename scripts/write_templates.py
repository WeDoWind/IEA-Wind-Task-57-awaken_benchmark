#!/usr/bin/env python
"""Regenerate ``templates/awaken/`` from :data:`awaken_benchmark.templates.TEMPLATES`.

    python scripts/write_templates.py

Writes the three CDL files and the variable tables of the README (between its
``<!-- variables:start -->`` and ``<!-- variables:end -->`` markers). The tests fail if the
shipped files and the schema disagree, so run this after changing the schema.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from awaken_benchmark import templates  # noqa: E402

FOLDER = ROOT / "templates" / "awaken"
START, END = "<!-- variables:start -->", "<!-- variables:end -->"


def variables_section() -> str:
    """The README's generated part: one collapsible table per template."""
    parts = [START, ""]
    for spec in templates.TEMPLATES.values():
        parts += [f"<details><summary><b>{spec.name}</b> - {len(spec.variables)} "
                  f"variables, {spec.used_by}</summary>", "",
                  templates.markdown(spec), "", "</details>", ""]
    parts.append(END)
    return "\n".join(parts)


def main() -> int:
    FOLDER.mkdir(parents=True, exist_ok=True)
    for name in templates.TEMPLATES:
        (FOLDER / f"template_{name}.cdl").write_text(templates.cdl(name))
    readme = FOLDER / "README.md"
    text = readme.read_text()
    head, rest = text.split(START, 1)
    _, tail = rest.split(END, 1)
    readme.write_text(head + variables_section() + tail)
    print(f"wrote {FOLDER.relative_to(ROOT)}: "
          + ", ".join(f"template_{n}.cdl" for n in templates.TEMPLATES) + ", README tables")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
