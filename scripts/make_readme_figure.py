"""
Draw the README's headline figure: ClinTox test AUC with raw vs canonical SMILES.

    python -m scripts.make_readme_figure

Reads the generated leakage table in paper/draft.md (itself checked against the archives by
scripts.check_paper), so the figure cannot drift from the paper. Writes a light and a dark
PNG to docs/img/ for GitHub's <picture> element.
"""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "img"

THEMES = {
    "light": dict(bg="#ffffff", ink="#1f2328", muted="#59636e", grid="#d1d9e0",
                  raw="#f47230", canon="#257de0"),
    "dark": dict(bg="#0d1117", ink="#f0f6fc", muted="#9198a1", grid="#3d444d",
                 raw="#e76624", canon="#338ced"),
}
NAMES = {
    "seq only (frozen ChemBERTa)": "ChemBERTa alone (frozen)",
    "`gated`, no graph": "Fusion: gated, no graph",
    "`concat`": "Fusion: concat",
    "`gated`": "Fusion: gated",
    "`xattn`": "Fusion: cross-attention",
    "`bilinear`": "Fusion: bilinear",
    "`proposed`": "Fusion: proposed",
}


def leakage_rows(dataset="ClinTox"):
    text = (ROOT / "paper" / "draft.md").read_text(encoding="utf-8")
    block = text.split("<!-- BEGIN GENERATED: leakage_table -->")[1].split("<!--")[0]
    rows, reference = [], None
    for line in block.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) != 6 or cells[0] != dataset:
            continue
        if cells[1] in NAMES:
            rows.append((NAMES[cells[1]], float(cells[2]), float(cells[3]), cells[4]))
        elif cells[1].startswith("`gin_ref`"):
            reference = float(cells[2])
    if len(rows) != len(NAMES) or reference is None:
        raise SystemExit("leakage table in paper/draft.md is not in the expected shape")
    return rows, reference


def draw(theme, rows, gin):
    t = THEMES[theme]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11})
    fig, ax = plt.subplots(figsize=(9.2, 4.4), dpi=200)
    fig.patch.set_facecolor(t["bg"])
    ax.set_facecolor(t["bg"])
    y = list(range(len(rows)))[::-1]
    for yi, (name, raw, canon, change) in zip(y, rows):
        ax.plot([canon, raw], [yi, yi], color=t["grid"], lw=2, zorder=1, solid_capstyle="round")
        ax.scatter([raw], [yi], s=70, color=t["raw"], edgecolor=t["bg"], linewidth=2, zorder=3)
        ax.scatter([canon], [yi], s=70, color=t["canon"], edgecolor=t["bg"], linewidth=2, zorder=3)
        ax.text(1.003, yi, change.replace("-", "\u2212"), va="center", ha="left", color=t["ink"], fontsize=10)
    top = y[0]
    name, raw, canon, _ = rows[0]
    ax.text(raw, top + 0.42, f"{raw:.3f}", ha="center", color=t["ink"], fontsize=10)
    ax.text(canon, top + 0.42, f"{canon:.3f}", ha="center", color=t["ink"], fontsize=10)
    ax.axvline(gin, color=t["muted"], lw=1.2, ls=(0, (4, 3)), zorder=0)
    ax.text(gin, -0.95, f"2-layer GIN, reads no SMILES: {gin:.3f}", ha="center", va="center",
            color=t["muted"], fontsize=9.5, bbox=dict(boxstyle="square,pad=0.25", fc=t["bg"], ec="none"))
    ax.set_yticks(y, [r[0] for r in rows], color=t["ink"])
    ax.set_xlim(0.77, 1.0)
    ax.set_ylim(-1.35, len(rows) - 0.3)
    ax.set_xlabel("ClinTox test AUC (mean of five scaffold splits)", color=t["muted"])
    ax.tick_params(colors=t["muted"], length=0)
    ax.grid(axis="x", color=t["grid"], lw=0.6, alpha=0.6)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.text(1.003, len(rows) - 0.55, "change", ha="left", color=t["muted"], fontsize=9.5)
    handles = [plt.Line2D([], [], ls="", marker="o", ms=8, color=t["raw"], label="Raw SMILES (notation leaks the label)"),
               plt.Line2D([], [], ls="", marker="o", ms=8, color=t["canon"], label="Canonical SMILES (leak removed)")]
    leg = ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(-0.02, 1.0), ncol=2,
                    frameon=False, labelcolor=t["ink"], handletextpad=0.3, columnspacing=1.6)
    fig.suptitle("Without the notation leak, fusion loses to a plain graph network",
                 x=0.01, ha="left", y=0.985, color=t["ink"], fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 0.97, 0.975))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"notation_leak_{theme}.png"
    fig.savefig(path, facecolor=t["bg"])
    plt.close(fig)
    return path


if __name__ == "__main__":
    rows, gin = leakage_rows()
    for theme in THEMES:
        print(draw(theme, rows, gin))
