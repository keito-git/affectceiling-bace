"""Regenerate Fig. 6 (multi-model reach) INCLUDING the few-shot LLM capability
class, reusing make_figures.py unchanged (style, palette, save helper, Times).

Same figure grammar as make_figures.fig6_multimodel_reach (R_EB(raw) with 95% CI
+ conservative-end R with 95% CI, R=1 line, models ordered by Err_SOTA), extended
to the 4th model (openai/gpt-4o-mini few-shot) and with the y-limit widened so the
lower conservative-end reach of the weaker LLM is visible. make_figures.py is not
modified; we only import its constants/helpers. Overwrites figures/fig6_*, which
was backed up to figures/backup_pre_llm/ before this run.
"""
from __future__ import annotations

import numpy as np

import make_figures as mf
import matplotlib.pyplot as plt


def fig6_multimodel_reach_with_llm():
    mm = mf._load("e2_multimodel.csv")
    mm = mm[mm.protocol == "P1"].copy()
    disp = {"bhadresh_bert": "bhadresh\nBERT",
            "SamLowe_roberta_base": "SamLowe\nRoBERTa",
            "monologg_bert": "monologg\nBERT",
            "gpt4omini_fewshot": "GPT-4o-mini\nfew-shot"}
    grans = ["L1", "L2"]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.2), sharey=True)
    for ax, gran in zip(axes, grans):
        sub = mm[mm.granularity == gran].sort_values("Err_SOTA")
        x = np.arange(len(sub))
        rv = sub.R_EB_raw.values
        rlo = rv - sub.R_EB_raw_lo.values
        rhi = sub.R_EB_raw_hi.values - rv
        ax.errorbar(x, rv, yerr=[rlo, rhi], fmt="o", ms=8, color=mf.C_EB,
                    ecolor=mf.C_EB, elinewidth=1.5, capsize=4, zorder=4,
                    label="$R_{\\mathrm{EB}}$ (raw), 95% CI")
        cv = sub.R_cons.values
        clo = cv - sub.R_cons_lo.values
        chi = sub.R_cons_hi.values - cv
        ax.errorbar(x, cv, yerr=[clo, chi], fmt="D", ms=6, mfc="white",
                    color=mf.C_PLUGIN, ecolor=mf.C_PLUGIN, elinewidth=1.3,
                    mew=1.4, capsize=3.5, zorder=3,
                    label="conservative end $R$, 95% CI")
        for xi, v, lo_, hi_ in zip(x, rv, sub.R_EB_raw_lo.values,
                                   sub.R_EB_raw_hi.values):
            ax.text(xi, hi_ + 0.012, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=7.6, color=mf.INK)
        ax.axhline(1.0, color="#b03a3a", lw=1.1, ls=(0, (5, 3)), zorder=2)
        ax.text(len(sub) - 0.5, 1.0, " R=1", color="#b03a3a", fontsize=8,
                ha="right", va="bottom")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{disp.get(m, m)}\nErr={e:.3f}"
                            for m, e in zip(sub.model.values,
                                            sub.Err_SOTA.values)],
                           fontsize=8)
        ax.set_title(f"GoEmotions {gran}", fontsize=10)
        ax.set_xlim(-0.6, len(sub) - 0.4)
        mf._style_ax(ax)
        ax.yaxis.grid(True, color=mf.GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Reach  $R = C\\,/\\,\\mathrm{Err}_{\\mathrm{SOTA}}$")
    ymin = float(min(mm.R_cons_lo.min(), mm.R_cons.min())) - 0.03
    axes[0].set_ylim(min(0.22, ymin), 1.10)
    axes[1].legend(loc="center left", frameon=False, fontsize=8,
                   bbox_to_anchor=(0.02, 0.55))
    fig.tight_layout()
    mf._save(fig, "fig6_multimodel_reach")


if __name__ == "__main__":
    print("Fig.6 multi-model reach (HF3 + few-shot LLM)")
    fig6_multimodel_reach_with_llm()
