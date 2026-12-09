"""Collect every result JSON under results/ and print summary tables.

python collect.py            # prints to the terminal and writes results/summary.md
"""
import glob, json, os, statistics as st
from collections import defaultdict

SNR = ["4", "5", "6"]
out = []
def P(s=""):
    print(s); out.append(s)
def f(x, nd=2):
    return "  -  " if x is None else f"{x:.{nd}f}"

# ---------------- classical
P("## Classical decoders: -ln(BER) over coded bits / FER   (Eb/N0 = 4 / 5 / 6 dB)\n")
P("| code | states | decoder | -ln(BER) | FER | frame errors |"); P("|---|---|---|---|---|---|")
for path in sorted(glob.glob("results/classical/classical_*.json")):
    j = json.load(open(path)); r = j["results"]
    decs = list(next(iter(r.values())).keys())
    for d in decs:
        P(f"| {j['code']} | {j['states']} | {d} | " + " / ".join(f(r[s][d]["neg_ln_ber"]) if s in r else "  -  " for s in SNR) + " | "
          + " / ".join(f"{r[s][d]['fer']:.2e}" if s in r else "-" for s in SNR) + " | "
          + " / ".join(str(r[s][d]["frame_err"]) if s in r else "-" for s in SNR) + " |")

# ---------------- neural
runs = defaultdict(list)
for path in sorted(glob.glob("results/neural/*.json")):
    j = json.load(open(path))
    runs[(j["code"], j["tie"], j["prior"], j["pcm"], j["d"])].append(j)
P("\n## Neural decoders: -ln(BER) / FER, mean over seeds (std in parentheses when more than one seed)\n")
P("| code | tie | prior | PCM | d | params | seeds | -ln(BER) 4/5/6 dB | FER 4/5/6 dB | shift-equivariance gap |")
P("|---|---|---|---|---|---|---|---|---|---|")
for key in sorted(runs):
    js = runs[key]
    def agg(field, s):
        v = [j["results"][s][field] for j in js if s in j["results"] and j["results"][s][field] is not None]
        if not v: return "-"
        if field == "fer": return f"{st.mean(v):.2e}"
        return f"{st.mean(v):.2f}" + (f" ({st.stdev(v):.2f})" if len(v) > 1 else "")
    eq = st.mean(j["equivariance"]["max_rel_output_diff"] for j in js)
    P(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | {key[4]} | {js[0]['params']:,} | {len(js)} | "
      + " / ".join(agg("neg_ln_ber", s) for s in SNR) + " | " + " / ".join(agg("fer", s) for s in SNR) + f" | {eq:.1e} |")
    if any(j["epochs"] != js[0]["epochs"] for j in js):
        P(f"|  | WARNING: seeds of this row were trained for different numbers of epochs |||||||||")
P("\nPer-seed values:")
for key in sorted(runs):
    for j in sorted(runs[key], key=lambda j: j["seed"]):
        P(f"- {j['run']} (epochs {j['epochs']}): " + " / ".join(f(j["results"][s]["neg_ln_ber"]) for s in SNR if s in j["results"]))

# ---------------- timing
for path in sorted(glob.glob("results/timing*/timing_*.json")):
    j = json.load(open(path))
    P(f"\n## Timing on one device: {j['device']} {j.get('gpu') or ''} threads={j.get('threads')}   (microseconds per frame)\n")
    for code, r in j["results"].items():
        P(f"**{code}** ({r['states']} states): exact ML = {r['acs_exact_ml']:,} ACS operations, WAVA(2) <= {r['acs_wava2_max']:,}, "
          f"BC-TCCT = {r['flops_bctcct']:.2e} FLOPs")
        for B, row in r["us_per_frame"].items():
            P(f"- batch {B}: " + "; ".join(f"{k} {v:.1f}" for k, v in row.items()))
os.makedirs("results", exist_ok=True)
open("results/summary.md", "w").write("\n".join(out) + "\n")
print("\nwrote results/summary.md")
