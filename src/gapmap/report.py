"""A4 reports ('Why this zone?', hexagon fact sheet, province / district summary): HTML via Jinja2
(print to PDF in the browser), PDF via WeasyPrint if installed."""
from __future__ import annotations

import math
import os
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .config import REPO_ROOT

TEMPLATES = REPO_ROOT / "reports" / "templates"


def _num(v) -> str:
    return "–" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{round(v):,}"


def _big(v) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "–"
    if v >= 1e6:
        return f"{v / 1e6:.1f} M"
    if v >= 1e4:
        return f"{v / 1e3:.0f} k"
    return f"{round(v):,}"


def _pct(v) -> str:
    return "–" if v is None else f"{100 * v:.0f}%"


def environment() -> Environment:
    env = Environment(loader=FileSystemLoader(TEMPLATES), autoescape=select_autoescape(["html"]))
    env.filters.update(num=_num, big=_big, pct=_pct)
    return env


def render_html(context: dict, template: str = "zone_report.html") -> str:
    return environment().get_template(template).render(**context)


# Windows: WeasyPrint loads Pango from MSYS2 (pacman -S mingw-w64-ucrt-x86_64-pango). Its DLL folder
# is passed with WEASYPRINT_DLL_DIRECTORIES instead of changing PATH; an existing value wins.
PANGO_DIRS = [r"C:\msys64\ucrt64\bin", r"C:\msys64\mingw64\bin"]


def use_msys2_pango() -> str | None:
    """Point WeasyPrint at the MSYS2 Pango DLLs on Windows; returns the folder used (or None)."""
    if os.name != "nt" or os.environ.get("WEASYPRINT_DLL_DIRECTORIES"):
        return os.environ.get("WEASYPRINT_DLL_DIRECTORIES")
    for d in PANGO_DIRS:
        if os.path.exists(os.path.join(d, "libpango-1.0-0.dll")):
            os.environ["WEASYPRINT_DLL_DIRECTORIES"] = d
            return d
    return None


def pdf_available() -> bool:
    use_msys2_pango()
    try:
        import weasyprint  # noqa: F401
        return True
    except Exception:          # OSError when Pango is missing
        return False


def render_pdf(context: dict, out_path: str | Path | None = None, template: str = "zone_report.html") -> bytes:
    use_msys2_pango()
    from weasyprint import HTML  # imported lazily: needs system libraries (pango)

    pdf = HTML(string=render_html(context, template), base_url=str(TEMPLATES)).write_pdf()
    if out_path:
        Path(out_path).write_bytes(pdf)
    return pdf
