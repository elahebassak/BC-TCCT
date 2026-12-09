"""Build every figure and table of the supplementary material from the result files in results/.

Run from the repository root:
    python supplementary/make_figures.py                # reads results/, writes supplementary/figures and supplementary/tables

The values of ECCT_pm, the mask ablation and BC-TCCT for the codes without new runs are the entries of
Table 2 of the ICASSP paper (dictionary PAPER below).  Everything else is read from results/.
"""
import glob, json, math, os, statistics as st, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "supplementary", "figures")
TAB = os.path.join(ROOT, "supplementary", "tables")
os.makedirs(FIG, exist_ok=True); os.makedirs(TAB, exist_ok=True)

SNR, EB = ["4", "5", "6"], [4, 5, 6]
CODES = ["(2,1,3)", "(2,1,4)", "(3,2,3)", "(2,1,7)", "(3,1,7)"]
TAG = {c: c.strip("()").replace(",", "") for c in CODES}
STATES = {"(2,1,3)": 4, "(2,1,4)": 8, "(3,2,3)": 16, "(2,1,7)": 64, "(3,1,7)": 64}
NK = {"(2,1,3)": "[80,40]", "(2,1,4)": "[80,40]", "(3,2,3)": "[120,80]", "(2,1,7)": "[40,20]", "(3,1,7)": "[120,40]"}
STD = {"(2,1,7)": "802.11 ", "(3,1,7)": "LTE "}
PAPER = {  # Table 2 of the paper, -ln(BER) over coded bits at 4/5/6 dB
    "(2,1,3)": dict(ecct=[6.21, 8.04, 10.40], mask=[6.74, 8.67, 11.10], bc=[6.75, 8.69, 11.03]),
    "(2,1,4)": dict(ecct=[5.76, 7.65, 9.82], mask=[7.08, 9.40, 12.20], bc=[7.16, 9.54, 12.12]),
    "(3,2,3)": dict(ecct=[6.68, 9.19, 12.30], mask=[7.13, 9.68, 12.80], bc=[7.33, 10.04, 13.05]),
    "(2,1,7)": dict(ecct=[4.54, 6.11, 8.27], mask=[5.01, 6.78, 9.36], bc=[5.25, 7.19, 9.66]),
    "(3,1,7)": dict(ecct=[3.31, 4.59, 6.48], mask=[3.94, 5.60, 7.88], bc=[4.25, 6.13, 8.77]),
}

cl = {c: json.load(open(os.path.join(RES, "classical", f"classical_{TAG[c]}.json")))["results"] for c in CODES}
C = lambda c, d, f="neg_ln_ber": [cl[c][s][d][f] for s in SNR]
neural = {}
for p in glob.glob(os.path.join(RES, "neural", "*.json")):
    j = json.load(open(p)); neural.setdefault((j["code"], j["tie"], j["prior"]), []).append(j)
def N(c, tie, f="neg_ln_ber"):
    js = sorted(neural[(c, tie, "dist")], key=lambda j: j["seed"])
    v = np.array([[j["results"][s][f] for s in SNR] for j in js])
    return v.mean(0), (v.std(0, ddof=1) if len(js) > 1 else None), js
TM = {os.path.basename(p)[7:-5]: json.load(open(p)) for p in glob.glob(os.path.join(RES, "timing", "timing_*.json"))}

f2 = lambda x: f"{x:.2f}"
trip = lambda v: "/".join(f2(x) for x in v).replace("/-", "/$-$")
sci = lambda x: f"{x:.1e}".replace("e-0", "e-").replace("e+0", "e+")
def save(name, s):
    open(os.path.join(TAB, name + ".tex"), "w").write(s.strip() + "\n")

plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 7.5, "axes.labelsize": 7.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8, "pdf.fonttype": 42,
                     "axes.linewidth": 0.6, "mathtext.fontset": "dejavuserif"})
COL = dict(ml="black", w1="#8c8c8c", w2="#2ca02c", w4="#17becf", bc="#d62728", un="#1f77b4", eq="#ff7f0e",
           ecct="#9467bd", mask="#1f77b4")
def style(ax):
    ax.grid(True, which="both", alpha=0.25, lw=0.4); ax.tick_params(direction="in", which="both", top=True, right=True, pad=2)

# ====================================================================== Fig. 1: updated main BER comparison
fig, axs = plt.subplots(1, 5, figsize=(7.16, 1.95), sharey=True)
for ax, c in zip(axs, CODES):
    ax.semilogy(EB, np.exp(-np.array(C(c, "ML"))), "s-", color=COL["ml"], lw=1.1, ms=3.2, label="Exact ML", zorder=6)
    ax.semilogy(EB, np.exp(-np.array(C(c, "WAVA2"))), "^--", color=COL["w2"], lw=0.9, ms=3.2, label="WAVA(2)", zorder=5)
    ax.semilogy(EB, np.exp(-np.array(C(c, "WAVA1"))), "v:", color=COL["w1"], lw=0.9, ms=3.2, label="WAVA(1)")
    ax.semilogy(EB, np.exp(-np.array(PAPER[c]["ecct"])), "P:", color=COL["ecct"], lw=0.9, ms=3.4, label=r"ECCT$_{\mathrm{pm}}$")
    ax.semilogy(EB, np.exp(-np.array(PAPER[c]["bc"])), "o-", color=COL["bc"], lw=1.2, ms=3.2, label="BC-TCCT", zorder=7)
    ax.set_title(f"{STD.get(c, '')}{c} {NK[c]}\n{STATES[c]} states", fontsize=6.4, pad=3)
    ax.set_xticks(EB); ax.set_xlabel(r"$E_b/N_0$ (dB)", labelpad=1); style(ax)
axs[0].set_ylabel("BER"); axs[0].set_ylim(1e-9, 5e-2)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.03))
fig.tight_layout(rect=[0, 0.1, 1, 1], w_pad=0.4)
fig.savefig(os.path.join(FIG, "fig_ber_all.pdf"), bbox_inches="tight", pad_inches=0.02); plt.close(fig)

# ====================================================================== Table: updated main results
rows = []
for c in CODES:
    rows.append(f"{STD.get(c, '')}{c} {NK[c]} & {STATES[c]} & {trip(C(c, 'ML'))} & {trip(C(c, 'WAVA1'))} & {trip(C(c, 'WAVA2'))} & "
                f"{trip(C(c, 'WAVA4'))} & {trip(PAPER[c]['ecct'])} & {trip(PAPER[c]['mask'])} & \\textbf{{{trip(PAPER[c]['bc'])}}}\\\\")
save("tab_main", r"""
\begin{table*}[!t]
\caption{Updated main comparison: $-\ln(\mathrm{BER})$ at $E_b/N_0=4/5/6$\,dB (higher is better). Trellis decoders: new runs. Transformer decoders: Table~2 of the paper}
\label{tab:main}\centering\footnotesize\setlength{\tabcolsep}{3.4pt}
\begin{tabular}{lc cccc ccc}\toprule
& & \multicolumn{4}{c}{Trellis decoders} & \multicolumn{3}{c}{Transformer decoders (single forward pass)}\\
\cmidrule(lr){3-6}\cmidrule(lr){7-9}
Code & States & Exact ML & WAVA(1) & WAVA(2) & WAVA(4) & ECCT$_{\mathrm{pm}}$ & Mask ablation & BC-TCCT\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}
\end{table*}""")

# ====================================================================== Table: FER and frame errors (classical)
rows = []
for c in CODES:
    for k, (d, nm) in enumerate((("ML", "Exact ML"), ("WAVA1", "WAVA(1)"), ("WAVA2", "WAVA(2)"), ("WAVA4", "WAVA(4)"))):
        rows.append(f"{(STD.get(c, '') + c) if k == 0 else ''} & {nm} & " + "/".join(sci(cl[c][s][d]["fer"]) for s in SNR) +
                    " & " + "/".join(str(cl[c][s][d]["frame_err"]) for s in SNR) + " & " +
                    "/".join(f"{cl[c][s][d]['frames']:.1e}".replace("e+0", "e") for s in SNR) + r"\\")
    if c != CODES[-1]: rows.append(r"\midrule")
save("tab_fer_classical", r"""
\begin{table*}[!t]
\caption{Frame error rate, number of frame errors and number of simulated frames of the trellis decoders at 4/5/6\,dB}
\label{tab:ferc}\centering\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{llccc}\toprule
Code & Decoder & FER & Frame errors & Frames\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}
\end{table*}""")

# ====================================================================== Table: gap to ML
gap = {c: [m - b for m, b in zip(C(c, "ML"), PAPER[c]["bc"])] for c in CODES}
rows = [f"{c} & {STATES[c]} & {trip(gap[c])}\\\\" for c in CODES]
save("tab_gap", r"""
\begin{table}[!t]
\caption{Distance of BC-TCCT (Table~2 of the paper) to exact ML (new runs) in nats of $-\ln(\mathrm{BER})$ at 4/5/6\,dB}
\label{tab:gap}\centering\footnotesize
\begin{tabular}{lcc}\toprule Code & States & Gap to exact ML\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}
\end{table}""")

# ====================================================================== Timing
g = TM["cuda"]["results"]
fig, axs = plt.subplots(1, 2, figsize=(7.16, 1.9))
for ax, B in zip(axs, ["2048", "1"]):
    x = np.arange(len(CODES)); w = 0.2
    for k, (key, nm, col) in enumerate((("exact ML", "Exact ML", COL["ml"]), ("WAVA(2)", "WAVA(2)", COL["w2"]),
                                         ("BC-TCCT (tie=body, dist)", "BC-TCCT", COL["bc"]),
                                         ("equivariant (tie=full, dist)", "BC-TCCT, fully equivariant", COL["eq"]))):
        ax.bar(x + (k - 1.5) * w, [g[c]["us_per_frame"][B][key] for c in CODES], w, color=col, label=nm)
    ax.set_yscale("log"); ax.set_xticks(x); ax.set_xticklabels([f"{c}\n{STATES[c]} states" for c in CODES], fontsize=6.4)
    if B == "2048": ax.set_ylim(1, 300)
    ax.set_ylabel(r"$\mu$s per frame"); ax.set_title(f"NVIDIA H100, batch {B}", fontsize=7.5); ax.grid(True, axis="y", which="both", alpha=0.25, lw=0.4)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=[0, 0.1, 1, 1], w_pad=1.5)
fig.savefig(os.path.join(FIG, "fig_timing.pdf"), bbox_inches="tight", pad_inches=0.02); plt.close(fig)

rows = []
for c in CODES:
    r = g[c]; a, b = r["us_per_frame"]["2048"], r["us_per_frame"]["1"]
    rows.append(f"{c} & {STATES[c]} & {r['acs_exact_ml']:,} & $\\le${r['acs_wava2_max']:,} & {sci(r['flops_bctcct'])} & "
                f"{a['exact ML']:.1f} & {a['WAVA(2)']:.1f} & {a['BC-TCCT (tie=body, dist)']:.1f} & "
                f"{b['exact ML']:.0f} & {b['WAVA(2)']:.0f} & {b['BC-TCCT (tie=body, dist)']:.0f}\\\\".replace(",", "{,}"))
save("tab_timing", r"""
\begin{table*}[!t]
\caption{Arithmetic cost per frame and same-device decoding time on one NVIDIA H100 ($\mu$s per frame)}
\label{tab:timing}\centering\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{lc rrr rrr rrr}\toprule
& & \multicolumn{3}{c}{Operations per frame} & \multicolumn{3}{c}{GPU, batch 2048} & \multicolumn{3}{c}{GPU, batch 1}\\
\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}
Code & States & ML (ACS) & WAVA(2) (ACS) & BC-TCCT (FLOP) & ML & WAVA(2) & BC-TCCT & ML & WAVA(2) & BC-TCCT\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}
\end{table*}""")

rows = []
for c in CODES:
    a = TM["cpu_t1"]["results"][c]["us_per_frame"]["256"]; b = TM["cpu_t8"]["results"][c]["us_per_frame"]["256"]
    rows.append(f"{c} & {a['exact ML']:.0f} & {a['WAVA(2)']:.0f} & {a['BC-TCCT (tie=body, dist)']:.0f} & "
                f"{b['exact ML']:.0f} & {b['WAVA(2)']:.0f} & {b['BC-TCCT (tie=body, dist)']:.0f}\\\\")
save("tab_cpu", r"""
\begin{table}[!t]
\caption{Decoding time on the CPU of the same node, batch 256 ($\mu$s per frame)}
\label{tab:cpu}\centering\footnotesize\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{l rrr rrr}\toprule
& \multicolumn{3}{c}{1 thread} & \multicolumn{3}{c}{8 threads}\\\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Code & ML & WAVA(2) & BC-TCCT & ML & WAVA(2) & BC-TCCT\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}
\end{table}""")

# ====================================================================== Weight sharing and seeds
fig, axs = plt.subplots(2, 1, figsize=(3.45, 3.7))
for ax, c in zip(axs, ["(2,1,3)", "(2,1,7)"]):
    ax.semilogy(EB, np.exp(-np.array(C(c, "ML"))), "s-", color=COL["ml"], lw=1.1, ms=3.2, label="Exact ML")
    m, s, _ = N(c, "body")
    ax.errorbar(EB, np.exp(-m), yerr=[np.exp(-m) - np.exp(-(m + s)), np.exp(-(m - s)) - np.exp(-m)], fmt="o-",
                color=COL["bc"], lw=1.2, ms=3.2, capsize=2.5, label=r"BC-TCCT, shared (3 seeds, $\pm$1 std)")
    ax.semilogy(EB, np.exp(-N(c, "full")[0]), "D-.", color=COL["eq"], lw=1.0, ms=3, label="BC-TCCT, fully equivariant")
    ax.semilogy(EB, np.exp(-N(c, "none")[0]), "P:", color=COL["un"], lw=1.0, ms=3.6, label="Unshared weights")
    ax.set_yscale("log"); ax.set_title(f"{STD.get(c, '')}{c} {NK[c]}", fontsize=7.5, pad=2); ax.set_xticks(EB); ax.set_ylabel("BER"); style(ax)
axs[1].set_xlabel(r"$E_b/N_0$ (dB)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.02), fontsize=6.4)
fig.tight_layout(rect=[0, 0.08, 1, 1], h_pad=0.6)
fig.savefig(os.path.join(FIG, "fig_sharing.pdf"), bbox_inches="tight", pad_inches=0.02); plt.close(fig)

rows = []
for c in ["(2,1,3)", "(2,1,7)"]:
    for k, (tie, nm) in enumerate((("none", "Unshared weights"), ("body", "BC-TCCT (shared)"), ("full", "BC-TCCT, fully equivariant"))):
        m, s, js = N(c, tie); fer = N(c, tie, "fer")[0]
        val = "/".join(f"{a:.2f}" + (f"\\,({b:.2f})" if s is not None else "") for a, b in zip(m, s if s is not None else m))
        rows.append(f"{(STD.get(c, '') + c) if k == 0 else ''} & {nm} & {js[0]['params']:,} & {len(js)} & {val} & "
                    + "/".join(sci(x) for x in fer) + r"\\")
    rows.append(f" & Exact ML & & & {trip(C(c, 'ML'))} & " + "/".join(sci(x) for x in C(c, "ML", "fer")) + r"\\")
    if c == "(2,1,3)": rows.append(r"\midrule")
save("tab_sharing", r"""
\begin{table*}[!t]
\caption{Effect of quasi-cyclic weight sharing at identical architecture and training: $-\ln(\mathrm{BER})$ and FER at 4/5/6\,dB (three seeds: mean with standard deviation in parentheses)}
\label{tab:sharing}\centering\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{llrcll}\toprule
Code & Decoder & Parameters & Seeds & $-\ln(\mathrm{BER})$ & FER\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}
\end{table*}""")

rows = []
for c in ["(2,1,3)", "(2,1,7)"]:
    m, s, js = N(c, "body")
    for j in js:
        rows.append(f"{c} & {j['seed']} & {trip([j['results'][x]['neg_ln_ber'] for x in SNR])}\\\\")
    rows.append(f"{c} & mean & {trip(m)}\\\\")
    rows.append(f"{c} & paper, Table 2 & {trip(PAPER[c]['bc'])}\\\\")
    if c == "(2,1,3)": rows.append(r"\midrule")
save("tab_seeds", r"""
\begin{table}[!t]
\caption{BC-TCCT per training seed and comparison with Table~2 of the paper, $-\ln(\mathrm{BER})$ at 4/5/6\,dB}
\label{tab:seeds}\centering\footnotesize
\begin{tabular}{llc}\toprule Code & Seed & $-\ln(\mathrm{BER})$\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}
\end{table}""")

# ====================================================================== Equivariance
rows, equi = [], {}
for c in ["(2,1,3)", "(2,1,7)"]:
    for k, (tie, nm) in enumerate((("none", "Unshared weights"), ("body", "BC-TCCT (paper)"), ("full", "BC-TCCT, fully equivariant"))):
        m, s, js = N(c, tie)
        dev = st.mean(j["equivariance"]["max_rel_output_diff"] for j in js)
        idn = st.mean(j["equivariance"]["frames_with_identical_decision"] for j in js); equi[(c, tie)] = idn
        rows.append(f"{(STD.get(c, '') + c) if k == 0 else ''} & {nm} & {js[0]['params']:,} & {sci(dev)} & {100*idn:.1f}\\% & {trip(m)}\\\\")
    if c == "(2,1,3)": rows.append(r"\midrule")
save("tab_equi", r"""
\begin{table*}[!t]
\caption{Measured group-shift equivariance (512 test frames at 4\,dB, shift by one trellis section) and $-\ln(\mathrm{BER})$ at 4/5/6\,dB}
\label{tab:equi}\centering\footnotesize\setlength{\tabcolsep}{4.5pt}
\begin{tabular}{llrccc}\toprule
Code & Variant & Parameters & Output deviation & Identical decisions & $-\ln(\mathrm{BER})$\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}
\end{table*}""")

fig, ax = plt.subplots(figsize=(3.45, 1.75))
x = np.arange(2); w = 0.26
for k, (tie, nm, col) in enumerate((("none", "Unshared weights", COL["un"]), ("body", "BC-TCCT (paper)", COL["bc"]),
                                     ("full", "BC-TCCT, fully equivariant", COL["eq"]))):
    v = [100 * equi[(c, tie)] for c in ["(2,1,3)", "(2,1,7)"]]
    b = ax.bar(x + (k - 1) * w, v, w, color=col, label=nm)
    ax.bar_label(b, fmt="%.1f", fontsize=6, padding=1)
ax.set_xticks(x); ax.set_xticklabels(["(2,1,3)", "802.11 (2,1,7)"]); ax.set_ylim(80, 104)
ax.set_ylabel("Identical decisions (%)"); ax.grid(True, axis="y", alpha=0.25, lw=0.4)
ax.legend(frameon=False, fontsize=6.2, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_equivariance.pdf"), bbox_inches="tight", pad_inches=0.02); plt.close(fig)


# ====================================================================== compact column-width tables for the main text
rows = []
for c in ["(2,1,3)", "(2,1,7)"]:
    for k, (tie, nm) in enumerate((("none", "Unshared"), ("body", "BC-TCCT"), ("full", "Fully equiv."))):
        m_, s_, js = N(c, tie)
        rows.append(f"{c if k == 0 else ''} & {nm} & {js[0]['params']:,} & {trip(m_)}\\\\")
    rows.append(f" & Exact ML & & {trip(C(c, 'ML'))}\\\\")
    if c == "(2,1,3)": rows.append(r"\midrule")
save("tab_sharing_short", r"""
\begin{table}[!t]
\caption{Shared versus unshared weights, $-\ln(\mathrm{BER})$ at 4/5/6\,dB (BC-TCCT: mean of three seeds)}
\label{tab:sharingshort}\centering\footnotesize\setlength{\tabcolsep}{3.5pt}
\begin{tabular}{llrc}\toprule
Code & Decoder & Parameters & $-\ln(\mathrm{BER})$\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}
\end{table}""")

rows = []
for c in ["(2,1,3)", "(2,1,7)"]:
    for k, (tie, nm) in enumerate((("none", "Unshared"), ("body", "BC-TCCT"), ("full", "Fully equiv."))):
        m_, s_, js = N(c, tie)
        dev = st.mean(j["equivariance"]["max_rel_output_diff"] for j in js)
        rows.append(f"{c if k == 0 else ''} & {nm} & {js[0]['params']:,} & {sci(dev)} & {100*equi[(c, tie)]:.1f}\\%\\\\")
    if c == "(2,1,3)": rows.append(r"\midrule")
save("tab_equi_short", r"""
\begin{table}[!t]
\caption{Measured group-shift equivariance (512 frames at 4\,dB, shift by one trellis section)}
\label{tab:equishort}\centering\footnotesize\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{llrcc}\toprule
Code & Variant & Parameters & Output dev. & Identical decisions\\\midrule
""" + "\n".join(rows) + r"""
\bottomrule\end{tabular}
\end{table}""")

# ====================================================================== Components
have = lambda c: (c, "none", "dist") in neural and (c, "body", "dist") in neural
fig, ax = plt.subplots(figsize=(3.45, 2.0))
x = np.arange(len(CODES)); w = 0.26
ax.bar(x - w, [PAPER[c]["mask"][2] - PAPER[c]["ecct"][2] for c in CODES], w, color=COL["mask"], label=r"Square PCM, $d=2N$, sharing")
ax.bar(x, [PAPER[c]["bc"][2] - PAPER[c]["mask"][2] for c in CODES], w, color=COL["bc"], label="Circular distance prior")
ax.bar(x + w, [N(c, "body")[0][2] - N(c, "none")[0][2] if have(c) else np.nan for c in CODES], w, color=COL["eq"], label="Weight sharing alone")
ax.axhline(0, color="black", lw=0.6)
ax.set_xticks(x); ax.set_xticklabels([f"{c}\n{STATES[c]} st." for c in CODES], fontsize=6.2)
ax.set_ylabel(r"Gain in $-\ln$(BER) at 6 dB"); ax.grid(True, axis="y", alpha=0.25, lw=0.4)
ax.legend(frameon=False, fontsize=6.2, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_components.pdf"), bbox_inches="tight", pad_inches=0.02); plt.close(fig)

d = lambda a, b: trip([x - y for x, y in zip(a, b)])
save("tab_components", r"""
\begin{table*}[!t]
\caption{Contribution of each component in nats of $-\ln(\mathrm{BER})$ at 4/5/6\,dB}
\label{tab:comp}\centering\footnotesize\setlength{\tabcolsep}{4pt}
\begin{tabular}{lccccc}\toprule
Component (comparison) & (2,1,3) & (2,1,4) & (3,2,3) & 802.11 (2,1,7) & LTE (3,1,7)\\\midrule
Square PCM, $d=2N$, sharing (mask ablation vs.\ ECCT$_{\mathrm{pm}}$) & """ + " & ".join(d(PAPER[c]["mask"], PAPER[c]["ecct"]) for c in CODES) + r"""\\
Circular distance prior (BC-TCCT vs.\ mask ablation) & """ + " & ".join(d(PAPER[c]["bc"], PAPER[c]["mask"]) for c in CODES) + r"""\\
Weight sharing alone (shared vs.\ unshared, new runs) & """ + " & ".join(trip(N(c, "body")[0] - N(c, "none")[0]) if have(c) else "final version" for c in CODES) + r"""\\\midrule
Total gain of BC-TCCT over ECCT$_{\mathrm{pm}}$ & """ + " & ".join(d(PAPER[c]["bc"], PAPER[c]["ecct"]) for c in CODES) + r"""\\
\bottomrule\end{tabular}
\end{table*}""")

# ====================================================================== Gap versus states
fig, ax = plt.subplots(figsize=(3.45, 1.9))
for i, (s, mk, col) in enumerate(zip(SNR, ["o", "s", "^"], ["#1f77b4", "#ff7f0e", "#2ca02c"])):
    xs = [math.log2(STATES[c]) + (0.09 * (i - 1) if STATES[c] == 64 else 0) for c in CODES]
    ax.plot(xs, [gap[c][i] for c in CODES], mk, ms=4, color=col, label=f"{s} dB")
ax.set_xticks([2, 3, 4, 6]); ax.set_xlabel(r"$km=\log_2(\mathrm{trellis\ states})$"); ax.set_ylabel("Gap to exact ML (nats)")
style(ax); ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(FIG, "fig_gap_states.pdf"), bbox_inches="tight", pad_inches=0.02); plt.close(fig)


# ====================================================================== appendix copies placed exactly where they appear ([H])
for name in ["tab_fer_classical", "tab_cpu", "tab_sharing", "tab_seeds", "tab_equi"]:
    t = open(os.path.join(TAB, name + ".tex")).read()
    t = t.replace(r"\begin{table*}[!t]", r"\begin{table}[H]").replace(r"\end{table*}", r"\end{table}").replace(r"\begin{table}[!t]", r"\begin{table}[H]")
    save("app_" + name[4:], t)

# numbers quoted in the text, printed for checking
print("gap <=16 states:", round(min(min(gap[c]) for c in CODES[:3]), 2), "to", round(max(max(gap[c]) for c in CODES[:3]), 2))
print("WAVA2 gap to ML on (2,1,7):", [round(a - b, 2) for a, b in zip(C("(2,1,7)", "ML"), C("(2,1,7)", "WAVA2"))])
print("sharing gain:", np.round(N("(2,1,3)", "body")[0] - N("(2,1,3)", "none")[0], 2), np.round(N("(2,1,7)", "body")[0] - N("(2,1,7)", "none")[0], 2))
print("seed std max:", round(max(float(N(c, "body")[1].max()) for c in ["(2,1,3)", "(2,1,7)"]), 3))
print("BC-TCCT vs ECCT_pm:", {c: d(PAPER[c]["bc"], PAPER[c]["ecct"]) for c in CODES})
print("wrote", FIG, "and", TAB)
