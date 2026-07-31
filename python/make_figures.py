#!/usr/bin/env python3
"""Generate AffectCeiling result figures from real result CSVs.

All numeric values are read from results/*.csv (read-only). Nothing is fabricated;
values absent from the CSVs are not drawn. Outputs: figures/*.pdf and figures/*.png.

Font policy: Times New Roman across every figure.
"""
from __future__ import annotations

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "pdf.fonttype": 42,
    "font.size": 13,
    "axes.linewidth": 0.8,
    "axes.edgecolor": "#33333a",
    "xtick.color": "#33333a",
    "ytick.color": "#33333a",
    "axes.labelcolor": "#1a1a1f",
    "text.color": "#1a1a1f",
    "figure.dpi": 120,
})

C_PLUGIN = "#3466a5"
C_EB     = "#d98a2b"
C_NSB    = "#2a9d8f"
INK      = "#1a1a1f"
MUTED    = "#6a6a72"
GRID     = "#d8d8de"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)


def _load(name: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(RES, name))


def _save(fig, stem: str) -> None:
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(FIG, f"{stem}.{ext}"),
                    bbox_inches="tight",
                    dpi=(300 if ext == "png" else None))
    plt.close(fig)
    print(f"  saved figures/{stem}.pdf and figures/{stem}.png")


def _style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def fig2_predictability_map():
    ge = _load("e1prime_ceiling.csv")
    ge = ge[(ge.track == "full") & (~ge.deconv)]
    ext = _load("e_ext_ceiling.csv")
    binb = _load("e1prime_binary.csv")

    def ge_row(gran):
        r = ge[ge.granularity == gran].iloc[0]
        return dict(lo=r.ceil_plugin, lo_l=r.ceil_plugin_lo, lo_h=r.ceil_plugin_hi,
                    hi=r.ceil_nsb, hi_l=r.ceil_nsb_lo, hi_h=r.ceil_nsb_hi)

    def ext_row(mask):
        r = ext[mask].iloc[0]
        if r.ceil_EB >= r.ceil_NSB:
            hi, hi_l, hi_h, hi_est = r.ceil_EB, r.ceil_EB_lo, r.ceil_EB_hi, "EB"
        else:
            hi, hi_l, hi_h, hi_est = r.ceil_NSB, r.ceil_NSB_lo, r.ceil_NSB_hi, "NSB"
        return dict(lo=r.ceil_plugin, lo_l=r.ceil_plugin_lo, lo_h=r.ceil_plugin_hi,
                    hi=hi, hi_l=hi_l, hi_h=hi_h, hi_est=hi_est,
                    base=r.base_rate_pos)

    l1 = ge_row("L1")
    l2 = ge_row("L2")
    irony = ext_row((ext.dataset == "EPIC") & (ext.track == "full"))
    offn = ext_row((ext.dataset == "MD-Agreement") & (ext.track == "full"))
    br = ext[(ext.dataset == "BRIGHTER") & (ext.view == "binary") & (ext.unit == "macro_6emo")].iloc[0]
    if br.ceil_EB >= br.ceil_NSB:
        br_hi, br_hi_est = br.ceil_EB, "EB"
    else:
        br_hi, br_hi_est = br.ceil_NSB, "NSB"
    br_base = ext[(ext.dataset == "BRIGHTER") & (ext.view == "binary") & (ext.unit == "per_emotion")].base_rate_pos.mean()
    ge_floor = binb.e_star_k.mean()

    items = [
        ("EPIC sarcasm\n(binary)", irony["lo"], irony["lo_l"], irony["lo_h"],
         irony["hi"], irony["hi_l"], irony["hi_h"], irony["hi_est"],
         f"base {irony['base']:.2f}", "binary"),
        ("MD-Agr. aggressiveness\n(binary)", offn["lo"], offn["lo_l"], offn["lo_h"],
         offn["hi"], offn["hi_l"], offn["hi_h"], offn["hi_est"],
         f"base {offn['base']:.2f}", "binary"),
        ("BRIGHTER emotion\n(binary macro)", br.ceil_plugin, np.nan, np.nan,
         br_hi, np.nan, np.nan, br_hi_est, f"base {br_base:.2f}", "binary"),
        ("GoEmotions binary floor\n(macro $e^*$)", ge_floor, np.nan, np.nan,
         ge_floor, np.nan, np.nan, "NSB", "macro floor", "binary"),
        ("GoEmotions L1\n(K=4)", l1["lo"], l1["lo_l"], l1["lo_h"],
         l1["hi"], l1["hi_l"], l1["hi_h"], "NSB", "K=4", "multi"),
        ("GoEmotions L2\n(K=7)", l2["lo"], l2["lo_l"], l2["lo_h"],
         l2["hi"], l2["hi_l"], l2["hi_h"], "NSB", "K=7", "multi"),
    ]
    y = np.arange(len(items))[::-1]

    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    for yi, it in zip(y, items):
        lab, lo, lol, loh, hi, hil, hih, hi_est, annot, grp = it
        col = "#4a4a55" if grp == "binary" else MUTED
        hi_col = C_EB if hi_est == "EB" else C_NSB
        ax.plot([lo, hi], [yi, yi], color=col, lw=6, alpha=0.22,
                solid_capstyle="round", zorder=1)
        if not np.isnan(lol):
            ax.errorbar(lo, yi, xerr=[[lo - lol], [loh - lo]], fmt="o",
                        ms=6.5, color=C_PLUGIN, ecolor=C_PLUGIN, elinewidth=1.2,
                        capsize=2.5, zorder=3)
        else:
            ax.plot(lo, yi, "o", ms=6.5, color=C_PLUGIN, zorder=3)
        if abs(hi - lo) > 1e-6:
            if not np.isnan(hil):
                ax.errorbar(hi, yi, xerr=[[hi - hil], [hih - hi]], fmt="s",
                            ms=6.0, color=hi_col, ecolor=hi_col, elinewidth=1.2,
                            capsize=2.5, zorder=3)
            else:
                ax.plot(hi, yi, "s", ms=6.0, color=hi_col, zorder=3)
        ax.text(0.487, yi, annot, va="center", ha="right", fontsize=10.5,
                color=MUTED)

    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in items], fontsize=11.5)
    ax.set_xlabel("Irreducible-error ceiling  (lower = more predictable)")
    ax.set_xlim(0.0, 0.49)
    ax.axvline(0.415, color=GRID, lw=0.7)
    _style_ax(ax)
    ax.xaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.axhline(1.5, color=GRID, lw=0.8, ls=(0, (4, 3)))

    legend = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=C_PLUGIN,
               markersize=7, label="plug-in ceiling (+95% CI)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_EB,
               markersize=6.5, label="EB ceiling (+95% CI)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=C_NSB,
               markersize=6.5, label="NSB ceiling (+95% CI)"),
        Line2D([0], [0], color="#4a4a55", lw=6, alpha=0.22,
               label="bracket [plug-in, max(EB, NSB)]"),
    ]
    ax.legend(handles=legend, loc="lower left", frameon=False, fontsize=8.3,
              bbox_to_anchor=(0.02, 0.02))
    fig.tight_layout()
    _save(fig, "fig2_predictability_map")


def fig3_reach_estimator_dependence():
    e2 = _load("e2_decomposition.csv")
    d = e2[(e2.protocol == "P1") & (e2.granularity.isin(["L1", "L2"]))].copy()

    order = [("plugin", "raw"), ("plugin", "deconv"),
             ("mixEB", "raw"), ("mixEB", "deconv"),
             ("nsb", "raw"), ("nsb", "deconv")]
    col = {"plugin": C_PLUGIN, "mixEB": C_EB, "nsb": C_NSB}
    mk = {"raw": "o", "deconv": "D"}
    labelmap = {"plugin": "plug-in", "mixEB": "mix-EB", "nsb": "NSB"}

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.7), sharex=True)
    for ax, gran in zip(axes, ["L1", "L2"]):
        sub = d[d.granularity == gran]
        ypos = np.arange(len(order))[::-1]
        ylabels = []
        for yi, (est, dc) in zip(ypos, order):
            row = sub[(sub.estimator == est) & (sub.ceiling_track == dc)].iloc[0]
            R, Rl, Rh = row.R, row.R_lo, row.R_hi
            conservative = (est == "plugin" and dc == "deconv")
            ax.errorbar(R, yi, xerr=[[R - Rl], [Rh - R]], fmt=mk[dc],
                        ms=7.5 if conservative else 6.5,
                        color=col[est], ecolor=col[est], elinewidth=1.3,
                        capsize=2.6, mfc=(col[est] if dc == "raw" else "white"),
                        mew=1.4, zorder=3)
            ylabels.append(f"{labelmap[est]} / {dc}")
        ax.axvline(1.0, color="#b03a3a", lw=1.1, ls=(0, (5, 3)), zorder=2)
        ax.text(1.0, len(order) - 0.4, " R=1", color="#b03a3a", fontsize=10,
                ha="left", va="center")
        ax.set_yticks(ypos)
        ax.set_yticklabels(ylabels if gran == "L1" else [], fontsize=11)
        ax.set_xlabel("Reach  $R = C\\,/\\,\\mathrm{Err}_{\\mathrm{SOTA}}$")
        ax.set_title(f"GoEmotions {gran}", fontsize=12)
        ax.set_xlim(0.30, 1.12)
        _style_ax(ax)
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)

    legend = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=MUTED,
               markersize=7, label="raw counts"),
        Line2D([0], [0], marker="D", color=MUTED, markerfacecolor="white",
               markersize=6.5, mew=1.4, label="deconvolved"),
        Patch(facecolor=C_PLUGIN, label="plug-in"),
        Patch(facecolor=C_EB, label="mix-EB"),
        Patch(facecolor=C_NSB, label="NSB"),
    ]
    axes[1].legend(handles=legend, loc="lower left", frameon=False, fontsize=10)
    fig.tight_layout()
    _save(fig, "fig3_reach_estimator_dependence")


def fig4_label_headroom():
    binb = _load("e1prime_binary.csv").copy()
    e2 = _load("e2_decomposition.csv")
    pl = e2[(e2.granularity == "binary28_label") & (e2.protocol == "F1")][["estimator", "R"]]
    pl = pl.rename(columns={"estimator": "emotion", "R": "reach"})
    m = binb.merge(pl, on="emotion", how="left").sort_values("e_star_k")

    reached = m.reach >= 1.0
    colors = np.where(reached, C_NSB, C_PLUGIN)

    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    x = np.arange(len(m))
    ax.bar(x, m.e_star_k.values, color=colors, width=0.74,
           edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(m.emotion.values, rotation=55, ha="right", fontsize=10)
    ax.set_ylabel("Irreducible-error floor  $e^{*}_{k}$")
    ax.set_xlim(-0.7, len(m) - 0.3)
    _style_ax(ax)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)

    legend = [
        Patch(facecolor=C_NSB, label="SOTA reaches oracle F1 (R $\\geq$ 1)"),
        Patch(facecolor=C_PLUGIN, label="SOTA below oracle F1 (R $<$ 1)"),
    ]
    ax.legend(handles=legend, loc="upper left", frameon=False, fontsize=10.5)
    fig.tight_layout()
    _save(fig, "fig4_label_headroom")


def fig5_estimator_ceiling():
    ge = _load("e1prime_ceiling.csv")
    ge = ge[(ge.track == "full") & (~ge.deconv)]

    ests = [("plug-in", "ceil_plugin", "ceil_plugin_lo", "ceil_plugin_hi", C_PLUGIN),
            ("mix-EB", "ceil_mixEB", "ceil_mixEB_lo", "ceil_mixEB_hi", C_EB),
            ("NSB", "ceil_nsb", "ceil_nsb_lo", "ceil_nsb_hi", C_NSB)]
    grans = ["L1", "L2"]

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    w = 0.24
    gx = np.arange(len(grans))
    for j, (name, cc, lo, hi, color) in enumerate(ests):
        vals, los, his = [], [], []
        for g in grans:
            r = ge[ge.granularity == g].iloc[0]
            vals.append(r[cc]); los.append(r[cc] - r[lo]); his.append(r[hi] - r[cc])
        xpos = gx + (j - 1) * w
        ax.bar(xpos, vals, width=w, color=color, label=name,
               edgecolor="white", linewidth=0.6, zorder=3)
        ax.errorbar(xpos, vals, yerr=[los, his], fmt="none",
                    ecolor=INK, elinewidth=1.0, capsize=2.6, zorder=4)
        for xp, v in zip(xpos, vals):
            ax.text(xp, v + 0.008, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=9.5, color=INK)

    ax.set_xticks(gx)
    ax.set_xticklabels(["GoEmotions L1 (K=4)", "GoEmotions L2 (K=7)"])
    ax.set_ylabel("Irreducible-error ceiling")
    ax.set_ylim(0, 0.46)
    _style_ax(ax)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=11, loc="upper left", ncol=3,
              columnspacing=1.1, handlelength=1.2)
    fig.tight_layout()
    _save(fig, "fig5_estimator_ceiling")


def fig6_multimodel_reach():
    mm = _load("e2_multimodel.csv")
    mm = mm[mm.protocol == "P1"].copy()
    disp = {"bhadresh_bert": "bhadresh\nBERT",
            "SamLowe_roberta_base": "SamLowe\nRoBERTa",
            "monologg_bert": "monologg\nBERT"}
    grans = ["L1", "L2"]

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 4.0), sharey=True)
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
        for xi, v, lo_, hi_ in zip(x, rv, sub.R_EB_raw_lo.values, sub.R_EB_raw_hi.values):
            ax.text(xi, hi_ + 0.012, f"{v:.3f}", ha="center", va="bottom",
                    fontsize=9.5, color=INK)
        ax.axhline(1.0, color="#b03a3a", lw=1.1, ls=(0, (5, 3)), zorder=2)
        ax.text(len(sub) - 0.5, 1.0, " R=1", color="#b03a3a", fontsize=10,
                ha="right", va="bottom")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{disp[m]}\nErr={e:.3f}"
                            for m, e in zip(sub.model.values, sub.Err_SOTA.values)],
                           fontsize=10)
        ax.set_title(f"GoEmotions {gran}", fontsize=12)
        ax.set_xlim(-0.6, len(sub) - 0.4)
        _style_ax(ax)
        ax.yaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Reach  $R = C\\,/\\,\\mathrm{Err}_{\\mathrm{SOTA}}$")
    axes[0].set_ylim(0.30, 1.10)
    axes[1].legend(loc="center left", frameon=False, fontsize=10,
                   bbox_to_anchor=(0.02, 0.62))
    fig.tight_layout()
    _save(fig, "fig6_multimodel_reach")


def fig7_estimator_compare():
    ec = _load("e_estimator_comparison.csv")
    b = ec[ec.block == "binary_bayes_floor"].set_index("method")
    order = [
        ("Ishida2023_direct_plugin", "Ishida 2023\n(direct plug-in)", C_PLUGIN),
        ("Ushio2025_softlabel_isotonic_simplified", "Ushio 2025\n(soft-label)", C_PLUGIN),
        ("BACE_BetaBinomial_EB_closedform", "BACE-EB\n(this work)", C_EB),
        ("BACE_NSB_K2_upper", "NSB\n(this work)", C_NSB),
    ]
    vals = [b.loc[k, "macro"] for k, _, _ in order]
    labels = [lab for _, lab, _ in order]
    colors = [c for _, _, c in order]
    plugin_floor = b.loc["Ishida2023_direct_plugin", "macro"]

    fig, ax = plt.subplots(figsize=(6.6, 4.0))
    x = np.arange(len(order))
    ax.bar(x, vals, width=0.64, color=colors, edgecolor="white",
           linewidth=0.6, zorder=3)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.0025, f"{v:.4f}", ha="center", va="bottom",
                fontsize=10.2, color=INK)
    ax.axhline(plugin_floor, color=C_PLUGIN, lw=1.0, ls=(0, (5, 3)), zorder=2)
    ax.text(len(order) - 0.45, plugin_floor + 0.002,
            "plug-in lower bracket", color=C_PLUGIN, fontsize=10,
            ha="right", va="bottom")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10.6)
    ax.set_ylabel("Binary irreducible-error floor  (macro)")
    ax.set_ylim(0, max(vals) * 1.18)
    _style_ax(ax)
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    _save(fig, "fig7_estimator_compare")


if __name__ == "__main__":
    print("Fig.2 predictability map"); fig2_predictability_map()
    print("Fig.3 reach estimator dependence"); fig3_reach_estimator_dependence()
    print("Fig.4 label headroom"); fig4_label_headroom()
    print("Fig.5 estimator ceiling"); fig5_estimator_ceiling()
    print("Fig.6 multi-model reach"); fig6_multimodel_reach()
    print("Fig.7 estimator comparison"); fig7_estimator_compare()
    print("Done.")
