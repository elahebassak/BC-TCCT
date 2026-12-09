"""Same-device latency of the classical and neural decoders, plus arithmetic operation counts.

Every decoder is timed on the SAME device (GPU by default; add --device cpu for a CPU-only comparison,
optionally with --threads 1), at batch sizes 1 and 2048, pure decode time with inputs already on the
device, after warm-up, with device synchronisation.

python time_decoders.py --out results/timing            # all five codes on the GPU
python time_decoders.py --device cpu --threads 1 --batches 1 256 --out results/timing_cpu
"""
import argparse, json, os, time
import torch
from codes import TBCode, CODES
from classical import Trellis
from model import TBDecoder


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def timeit(fn, dev, min_time=2.0, warmup=3):
    for _ in range(warmup):
        fn()
    sync(dev)
    n, t0 = 0, time.perf_counter()
    while True:
        fn(); n += 1
        sync(dev)
        el = time.perf_counter() - t0
        if el > min_time and n >= 3:
            return el / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codes", nargs="+", default=list(CODES))
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2048])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default="results/timing")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    os.makedirs(a.out, exist_ok=True)
    allres = {}
    for name in a.codes:
        code = TBCode(name); tr = Trellis(code, dev)
        models = {"BC-TCCT (tie=body, dist)": TBDecoder(code, "body", "dist").to(dev).eval(),
                  "mask ablation (tie=body, mask)": TBDecoder(code, "body", "mask").to(dev).eval(),
                  "equivariant (tie=full, dist)": TBDecoder(code, "full", "dist").to(dev).eval()}
        res = dict(states=code.S, N=code.N,
                   acs_per_viterbi_pass=code.L * code.S * code.U,
                   acs_exact_ml=code.S * code.L * code.S * code.U,
                   acs_wava2_max=2 * code.L * code.S * code.U,
                   flops_bctcct=models["BC-TCCT (tie=body, dist)"].flops_per_frame(), us_per_frame={})
        for B in a.batches:
            y = 1.0 + 0.5 * torch.randn(B, code.N, device=dev)
            yv = y.view(B, code.L, code.n)
            row = {}
            row["exact ML"] = 1e6 * timeit(lambda: tr.exact_ml(yv), dev) / B
            row["WAVA(2)"] = 1e6 * timeit(lambda: tr.wava(yv, 2), dev) / B
            row["WAVA(4)"] = 1e6 * timeit(lambda: tr.wava(yv, 4), dev) / B
            for k, m in models.items():
                row[k] = 1e6 * timeit(lambda: m(y), dev) / B
            res["us_per_frame"][str(B)] = row
            print(f"{name} batch={B} device={dev}: " + "  ".join(f"{k}={v:.1f}us" for k, v in row.items()), flush=True)
        print(f"{name}: ACS operations exact ML={res['acs_exact_ml']:,}  WAVA(2)<={res['acs_wava2_max']:,}  "
              f"BC-TCCT FLOPs={res['flops_bctcct']:.3e}", flush=True)
        allres[name] = res
    tag = f"{dev.type}" + (f"_t{a.threads}" if a.threads else "")
    json.dump(dict(device=str(dev), threads=a.threads, gpu=(torch.cuda.get_device_name(0) if dev.type == "cuda" else None),
                   results=allres), open(os.path.join(a.out, f"timing_{tag}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
