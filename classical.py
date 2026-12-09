"""Classical tail-biting decoders in PyTorch (run on CPU or GPU, batched):

  * exact ML : 2^{km} anchored Viterbi passes (all anchors processed in parallel);
  * WAVA(I)  : wrap-around Viterbi algorithm of Shao, Lin and Fossorier (IEEE Trans. Commun. 2003):
               - iteration 1 starts from equal state metrics, iteration i+1 starts from the final
                 state metrics of iteration i (metric hand-off);
               - after every iteration all 2^{km} survivors are traced back; those whose start state
                 equals their end state are tail-biting, and the best tail-biting survivor seen so far
                 (by its own path metric) is stored;
               - if the best survivor of the iteration is tail-biting, decoding stops and outputs it;
               - after I iterations the stored best tail-biting survivor is output; only if no
                 tail-biting survivor was ever found, the best survivor of the last iteration is output.

Usage
-----
python classical.py --code "(2,1,3)" --ebn0 4 5 6 --decoders ML WAVA1 WAVA2 WAVA4 \
       --min-fe 100 --max-frames 2e8 --time-limit-min 120 --out results/classical
"""
import argparse, json, math, os, time
import numpy as np
import torch
from codes import TBCode, CODES

NEG = float("-inf")


class Trellis:
    def __init__(self, code, device):
        self.c, self.dev = code, device
        self.S, self.U, self.L, self.n, self.k = code.S, code.U, code.L, code.n, code.k
        self.P0 = torch.as_tensor(code.PRED_S, device=device)                 # (S, U)
        self.P1 = torch.as_tensor(code.PRED_U, device=device)                 # (S, U)
        self.NXT = torch.as_tensor(code.NXT, device=device)
        self.OUT = torch.as_tensor(code.OUT, device=device)
        self.SGN = (1 - 2 * self.OUT).float()                                 # (S, U, n)
        self.offs, self.mem = code.offs, code.mem
        self.pow2 = (1 << torch.arange(self.k, device=device))

    # ---- encoder (information bits (B, L, k) -> coded bits (B, N))
    def encode(self, ubits):
        B = ubits.shape[0]
        s = torch.zeros(B, dtype=torch.long, device=self.dev)
        for i in range(self.k):
            for d in range(1, self.mem[i] + 1):
                s |= ubits[:, self.L - d, i].long() << int(self.offs[i] + self.mem[i] - d)
        uidx = (ubits.long() * self.pow2).sum(-1)
        v = torch.empty((B, self.L, self.n), dtype=torch.long, device=self.dev)
        for t in range(self.L):
            v[:, t] = self.OUT[s, uidx[:, t]]
            s = self.NXT[s, uidx[:, t]]
        return v.reshape(B, -1)

    def bits(self, uidx):
        return (uidx.long().unsqueeze(-1) >> torch.arange(self.k, device=self.dev)) & 1

    # ---- Viterbi over the L sections for A independent initial-metric vectors per frame
    def viterbi(self, y, init):
        """y: (B, L, n) channel values (positive = bit 0).  init: (B, A, S).  Returns the final metrics
        (B, A, S) and the survivor branch choices (L, B, A, S) as uint8."""
        B, A = init.shape[0], init.shape[1]
        met = init
        surv = torch.empty((self.L, B, A, self.S), dtype=torch.uint8, device=self.dev)
        for t in range(self.L):
            bm = torch.einsum("bn,sun->bsu", y[:, t], self.SGN)               # (B, S, U) by from-state
            cand = met[:, :, self.P0] + bm[:, self.P0, self.P1].unsqueeze(1)  # (B, A, S, U) by to-state
            met, kk = cand.max(-1)
            surv[t] = kk.to(torch.uint8)
        return met, surv

    def traceback(self, surv, a_idx, end):
        """surv: (L, B, A, S); a_idx: (B,) anchor index per frame; end: (B, E) end states.
        Returns the input labels (B, E, L) and the start states (B, E)."""
        B, E = end.shape
        ar = torch.arange(B, device=self.dev)
        s = end.clone()
        u = torch.empty((B, E, self.L), dtype=torch.uint8, device=self.dev)
        for t in range(self.L - 1, -1, -1):
            kk = surv[t][ar, a_idx].gather(1, s).long()                       # (B, E)
            u[:, :, t] = self.P1[s, kk].to(torch.uint8)
            s = self.P0[s, kk]
        return u, s

    # ---- exact maximum likelihood
    def exact_ml(self, y):
        B, S = y.shape[0], self.S
        init = torch.full((B, S, S), NEG, device=self.dev)
        idx = torch.arange(S, device=self.dev)
        init[:, idx, idx] = 0.0
        met, surv = self.viterbi(y, init)
        anchored = met[:, idx, idx]                                           # (B, S): start = end = a
        a = anchored.argmax(1)
        u, _ = self.traceback(surv, a, a.unsqueeze(1))
        return u[:, 0]

    # ---- wrap-around Viterbi
    def wava(self, y, iters):
        B, S = y.shape[0], self.S
        ar = torch.arange(B, device=self.dev)
        zero_a = torch.zeros(B, dtype=torch.long, device=self.dev)
        all_end = torch.arange(S, device=self.dev).unsqueeze(0).expand(B, S).contiguous()
        met = torch.zeros((B, 1, S), device=self.dev)
        best_tb_metric = torch.full((B,), NEG, device=self.dev)
        best_tb_u = torch.zeros((B, self.L), dtype=torch.uint8, device=self.dev)
        last_u = torch.zeros((B, self.L), dtype=torch.uint8, device=self.dev)
        done = torch.zeros(B, dtype=torch.bool, device=self.dev)
        n_iter = torch.zeros(B, dtype=torch.long, device=self.dev)
        for _ in range(iters):
            init = met
            met, surv = self.viterbi(y, init)
            u_all, start = self.traceback(surv, zero_a, all_end)              # (B, S, L), (B, S)
            m_end = met[:, 0]                                                 # (B, S)
            path_metric = m_end - init[:, 0].gather(1, start)                 # metric of the L-section path itself
            is_tb = start == all_end
            cand = torch.where(is_tb, path_metric, torch.full_like(path_metric, NEG))
            cm, ce = cand.max(1)
            upd = (cm > best_tb_metric) & ~done
            best_tb_metric = torch.where(upd, cm, best_tb_metric)
            best_tb_u[upd] = u_all[ar, ce][upd]
            e_best = m_end.argmax(1)
            u_best = u_all[ar, e_best]
            last_u[~done] = u_best[~done]
            stop = is_tb[ar, e_best] & ~done
            best_tb_u[stop] = u_best[stop]
            best_tb_metric = torch.where(stop, torch.full_like(best_tb_metric, float("inf")), best_tb_metric)
            n_iter += (~done).long()
            done |= stop
            if bool(done.all()):
                break
            met = met - met.max(-1, keepdim=True).values                      # keep metrics bounded
        have_tb = best_tb_metric > NEG
        return torch.where(have_tb.unsqueeze(1), best_tb_u, last_u), n_iter

    def decode(self, name, y):
        if name == "ML":
            return self.exact_ml(y)
        assert name.startswith("WAVA")
        return self.wava(y, int(name[4:]))[0]


def default_chunk(code, device, decoders):
    """Frames per batch such that the survivor memory (L * B * A * S bytes) stays moderate."""
    A = code.S if "ML" in decoders else 1
    budget = 1.5e9 if device.type == "cuda" else 2.5e8
    return int(max(64, min(65536, budget // (code.L * A * code.S))))


def simulate(code, ebn0, decoders, device, min_fe=100, max_frames=1e8, time_limit=1e12, chunk=None, seed=0, log=print):
    tr = Trellis(code, device)
    g = torch.Generator(device=device).manual_seed(seed)
    sigma = math.sqrt(1.0 / (2.0 * code.R * 10 ** (ebn0 / 10.0)))
    chunk = chunk or default_chunk(code, device, decoders)
    st = {d: dict(bit_err=0, info_err=0, frame_err=0) for d in decoders}
    frames, t0, last = 0, time.time(), time.time()
    while frames < max_frames and min(v["frame_err"] for v in st.values()) < min_fe and time.time() - t0 < time_limit:
        u = torch.randint(0, 2, (chunk, code.L, code.k), generator=g, device=device)
        c = tr.encode(u)
        y = (1 - 2 * c).float() + sigma * torch.randn(c.shape, generator=g, device=device)
        yv = y.view(chunk, code.L, code.n)
        for d in decoders:                                                    # identical noise for all decoders
            uh = tr.bits(tr.decode(d, yv))
            ce = tr.encode(uh) != c
            st[d]["bit_err"] += int(ce.sum())
            st[d]["frame_err"] += int(ce.any(1).sum())
            st[d]["info_err"] += int((uh != u).sum())
        frames += chunk
        if time.time() - last > 60:
            last = time.time()
            log(f"  [{code.name} {ebn0} dB] frames={frames:.3g} " + " ".join(f"{d}:fe={st[d]['frame_err']}" for d in decoders))
    out = {}
    for d in decoders:
        ber = st[d]["bit_err"] / (frames * code.N)
        out[d] = dict(frames=frames, **st[d], ber=ber, info_ber=st[d]["info_err"] / (frames * code.K),
                      fer=st[d]["frame_err"] / frames, neg_ln_ber=(-math.log(ber) if ber > 0 else None))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, choices=list(CODES))
    ap.add_argument("--ebn0", type=float, nargs="+", default=[4, 5, 6])
    ap.add_argument("--decoders", nargs="+", default=["ML", "WAVA1", "WAVA2", "WAVA4"])
    ap.add_argument("--min-fe", type=int, default=100)
    ap.add_argument("--max-frames", type=float, default=2e8)
    ap.add_argument("--time-limit-min", type=float, default=120, help="wall-clock budget per SNR point")
    ap.add_argument("--chunk", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="results/classical")
    a = ap.parse_args()
    dev = torch.device(a.device)
    code = TBCode(a.code)
    os.makedirs(a.out, exist_ok=True)
    tag = a.code.strip("()").replace(",", "")
    path = os.path.join(a.out, f"classical_{tag}.json")
    res = json.load(open(path)).get("results", {}) if os.path.exists(path) else {}
    print(f"code {a.code} [N,K]=[{code.N},{code.K}] states={code.S} device={dev}", flush=True)
    for eb in a.ebn0:
        r = simulate(code, eb, a.decoders, dev, a.min_fe, a.max_frames, a.time_limit_min * 60, a.chunk, a.seed,
                     log=lambda s: print(s, flush=True))
        res[f"{eb:g}"] = r
        print(f"{a.code} Eb/N0={eb:g} dB: " + " | ".join(
            f"{d}: -lnBER={r[d]['neg_ln_ber'] if r[d]['neg_ln_ber'] is None else round(r[d]['neg_ln_ber'], 2)} "
            f"FER={r[d]['fer']:.3e} (fe={r[d]['frame_err']}, frames={r[d]['frames']:.3g})" for d in a.decoders), flush=True)
        json.dump(dict(code=a.code, N=code.N, K=code.K, states=code.S, results=res), open(path, "w"), indent=1)


if __name__ == "__main__":
    main()
