"""Render docs/EXPLANATION_METHOD_WRITEUP.md cleanly into a single-page root writeup.pdf."""

from __future__ import annotations

import logging
import re
import textwrap
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

from mobility_demand.config import DEFAULT_CONFIG

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def _clean_md_inline(text: str) -> str:
    """Strip Markdown inline formatting (**bold**, `code`, [label](url)) cleanly."""
    cleaned = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    cleaned = cleaned.replace("**", "").replace("`", "")
    return cleaned.strip()


def generate_writeup_pdf(
    md_path: Path | None = None,
    pdf_path: Path | None = None,
) -> Path:
    """Render the 1-page explanation write-up Markdown into a crisp 1-page US Letter PDF."""
    src = md_path or (DEFAULT_CONFIG.project_root / "docs" / "EXPLANATION_METHOD_WRITEUP.md")
    dst = pdf_path or (DEFAULT_CONFIG.project_root / "writeup.pdf")
    raw_lines = src.read_text(encoding="utf-8").splitlines()

    fig = plt.figure(figsize=(8.5, 11.0))
    ax = fig.add_axes([0.065, 0.045, 0.87, 0.91])
    ax.axis("off")

    y = 0.995
    title_drawn = False

    for raw in raw_lines:
        line = raw.strip()
        if not line or line == "---":
            y -= 0.007
            continue

        if line.startswith("# ") and not title_drawn:
            title = _clean_md_inline(line[2:])
            for t_line in textwrap.wrap(title, width=68):
                ax.text(
                    0.0,
                    y,
                    t_line,
                    fontsize=12.2,
                    fontweight="bold",
                    color="#0F172A",
                    va="top",
                    ha="left",
                    family="sans-serif",
                )
                y -= 0.021
            title_drawn = True
            continue

        if line.startswith("## "):
            y -= 0.005
            sec = _clean_md_inline(line[3:])
            ax.plot([0.0, 1.0], [y + 0.0025, y + 0.0025], color="#CBD5E1", linewidth=0.8)
            y -= 0.005
            ax.text(
                0.0,
                y,
                sec,
                fontsize=9.8,
                fontweight="bold",
                color="#1E3A8A",
                va="top",
                ha="left",
                family="sans-serif",
            )
            y -= 0.019
            continue

        if line.startswith("**") and not line.startswith("**1."):
            meta = _clean_md_inline(line)
            wrapped = textwrap.wrap(meta, width=116)
            for w in wrapped:
                ax.text(
                    0.0,
                    y,
                    w,
                    fontsize=8.0,
                    color="#475569",
                    va="top",
                    ha="left",
                    family="sans-serif",
                )
                y -= 0.0135
            continue

        is_bullet = line.startswith("- ") or bool(re.match(r"^\d+\.\s", line))
        content = _clean_md_inline(line[2:] if line.startswith("- ") else line)
        wrap_width = 112 if is_bullet else 116
        wrapped = textwrap.wrap(content, width=wrap_width)
        for idx, w in enumerate(wrapped):
            prefix = (
                "•  " if (line.startswith("- ") and idx == 0) else ("    " if is_bullet else "")
            )
            x_pos = 0.012 if line.startswith("- ") else (0.008 if is_bullet else 0.0)
            ax.text(
                x_pos,
                y,
                f"{prefix}{w}" if idx == 0 or not line.startswith("- ") else f"   {w}",
                fontsize=8.0,
                color="#0F172A",
                va="top",
                ha="left",
                family="sans-serif",
            )
            y -= 0.0132
        y -= 0.0025

    with PdfPages(dst) as pdf:
        pdf.savefig(fig, dpi=200)
    plt.close(fig)
    logger.info("Generated 1-page writeup PDF -> %s (final y=%.3f)", dst, y)
    if y < 0.0:
        logger.warning("Text overflowed lower margin (y=%.3f); consider tightening spacing.", y)
    return dst


if __name__ == "__main__":
    generate_writeup_pdf()
