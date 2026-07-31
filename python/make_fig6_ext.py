"""Regenerate Fig. 6 (multi-model reach) including the widened capability span:
the three base transformers plus the added stronger model (ModernBERT-large)
and the different-class few-shot LLM (gpt-4o-mini).

Reuses the exact figure style of make_figures.py (Times New Roman, palette,
save helpers) by importing it -- make_figures's module body only sets rcParams
and paths (main() is guarded), so importing does not run any other figure. This
is a NEW script; make_figures.py is not modified. Reads results/e2_multimodel.csv
(read-only); nothing is fabricated.
"""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from make_figures import (_load, _save, _style_ax, C_EB, C_PLUGIN, INK, GRID)

DISP = {
    "bhadresh_bert": "bhadresh\nBERT-base",
    "SamLowe_roberta_base": "SamLowe\nRoBERTa-base",
    "monologg_bert": "monologg\nBERT-base",
    "modernbert_large": "cirimus\nModernBERT-large",
    "gpt4omini_fewshot": "gpt-4o-mini\nfew-shot",
}


def main():
    mm = _load("e2_multimodel.csv")
    mm = mm[mm.protocol == "P1"].copy()
    grans = ["L1", "L2"]

    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), sharey=True)
    for ax, gran in zip(axes, grans):
        sub = mm[mm.granularity == gran].sort_values("Err_SOTA")
        x = np.arange(len(sub))
        rv = sub.R_EB_raw.values
        rlo = rv - sub.R_EB_raw_lo.values
        rhi = sub.R_EB_raw_hi.values - rv
        ax.errorbar(x, rv, yerr=[rlo, rhi], fmt="o", ms=8, color=C_EB,
                    ecolor=C_EB, elinewidth=1.5, capsize=4, zorder=4,
                    label="$R_{\\mathrm{EB}}$ (raw), 95% CI")
        cv = sub.R_cons.values
        clo = cv - sub.R_cons_lo.values
        chi = sub.R_cons_hi.values - cv
        ax.errorbar(x, cv, yerr=[clo, chi], fmt="D", ms=6, mfc="white",
                    color=C_PLUGIN, ecolor=C_PLUGIN, elinewidth=1.3, mew=1.4,
                    capsize=3.5, zorder=3, label="conservative end $R$, 95% CI")
        for xi, v, hi_ in zip(x, rv, sub.R_EB_raw_hi.values):
            ax.text(xi, hi_ + 0.012, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=9.4, color=INK)
        ax.axhline(1.0, color="#b03a3a", lw=1.1, ls=(0, (5, 3)), zorder=2)
        ax.text(len(sub) - 0.5, 1.0, " R=1", color="#b03a3a", fontsize=10,
                ha="right", va="bottom")
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{DISP.get(m, m)}\nErr={e:.3f}"
             for m, e in zip(sub.model.values, sub.Err_SOTA.values)],
            fontsize=9.5)
        ax.set_title(f"GoEmotions {gran}", fontsize=12)
        ax.set_xlim(-0.6, len(sub) - 0.4)
        _style_ax(ax)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Reach  $R = C\\,/\\,\\mathrm{Err}_{\\mathrm{SOTA}}$")
    ymin = float(np.nanmin(mm.R_cons.values)) - 0.05
    ymax = float(np.nanmax(mm.R_EB_raw_hi.values)) + 0.06
    axes[0].set_ylim(min(0.30, ymin), max(1.10, ymax))
    axes[1].legend(loc="center left", frameon=False, fontsize=10,
                   bbox_to_anchor=(0.02, 0.62))
    fig.tight_layout()
    _save(fig, "fig6_multimodel_reach")


if __name__ == "__main__":
    main()
