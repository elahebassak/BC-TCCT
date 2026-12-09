"""Train and evaluate a Transformer decoder variant for one tail-biting code.

Protocol (identical to the paper unless flags are changed): cross-entropy on the multiplicative-noise
target, Adam 1e-4 with cosine decay to 1e-6, batch 128, 1000 epochs of 1000 minibatches, all-zero
codeword, E_b/N_0 drawn uniformly from {2,...,7} dB per sample, 6 layers, final-epoch model evaluated on
random codewords.

The script checkpoints after every epoch and resumes automatically: resubmitting the same command
continues where the previous job stopped (use --time-budget-min a little below the SLURM limit).

Examples
--------
python train.py --code "(2,1,7)" --tie body --prior dist --seed 0          # BC-TCCT as in the paper
python train.py --code "(2,1,7)" --tie none --prior dist --seed 0          # unshared weights (Table 1 "full")
python train.py --code "(2,1,7)" --tie full --prior dist --seed 0          # exactly equivariant variant
python train.py --code "(2,1,7)" --tie none --prior mask --pcm rect --d 80 # ECCT at d = 2N, rectangular PCM
"""
import argparse, json, math, os, time
import torch
import torch.nn.functional as F
from codes import TBCode, CODES
from classical import Trellis
from model import TBDecoder


def run_name(a):
    tag = a.code.strip("()").replace(",", "")
    d = f"_d{a.d}" if a.d else ""
    return f"{tag}_tie-{a.tie}_prior-{a.prior}_pcm-{a.pcm}{d}_seed{a.seed}"


def sigma_of(ebn0, R):
    return math.sqrt(1.0 / (2.0 * R * 10 ** (ebn0 / 10.0)))


def train_batch(model, code, B, sigmas, device, gen):
    """All-zero codeword (valid for the syndrome-based, codeword-independent formulation)."""
    sig = sigmas[torch.randint(0, len(sigmas), (B, 1), generator=gen, device=device)]
    z = sig * torch.randn((B, code.N), generator=gen, device=device)
    y = 1.0 + z                                            # BPSK of the all-zero codeword
    out = model(y)
    target = (y < 0).float()                               # bin(sign(y * x)) with x = +1
    loss = F.binary_cross_entropy_with_logits(-out, target)
    with torch.no_grad():
        ber = (TBDecoder.hard_decision(out, y) != 0).float().mean().item()
    return loss, ber


@torch.no_grad()
def evaluate(model, code, ebn0_list, device, min_fe=100, min_frames=1e5, max_frames=2e7, batch=2048, seed=12345,
             time_limit=1e12, log=print):
    """Random codewords; codeword-bit BER and frame error rate (frame = whole codeword)."""
    model.eval()
    tr = Trellis(code, device)
    g = torch.Generator(device=device).manual_seed(seed)
    res = {}
    for eb in ebn0_list:
        sig = sigma_of(eb, code.R)
        be = fe = frames = 0
        t0 = time.time()
        while (frames < min_frames or fe < min_fe) and frames < max_frames and time.time() - t0 < time_limit:
            u = torch.randint(0, 2, (batch, code.L, code.k), generator=g, device=device)
            c = tr.encode(u)
            y = (1 - 2 * c).float() + sig * torch.randn(c.shape, generator=g, device=device)
            err = TBDecoder.hard_decision(model(y), y) != c
            be += int(err.sum()); fe += int(err.any(1).sum()); frames += batch
        ber = be / (frames * code.N)
        res[f"{eb:g}"] = dict(frames=frames, bit_err=be, frame_err=fe, ber=ber, fer=fe / frames,
                              neg_ln_ber=(-math.log(ber) if ber > 0 else None))
        log(f"  eval {eb:g} dB: -lnBER={res[f'{eb:g}']['neg_ln_ber']}  BER={ber:.3e}  FER={fe/frames:.3e}  "
            f"(frame errors {fe}, frames {frames})")
    return res


@torch.no_grad()
def equivariance_gap(model, code, device, batch=512, ebn0=4.0, seed=7):
    """Shift the received word by one trellis section (n positions) and compare with the shifted output.
    Returns the maximum absolute output difference relative to the output scale, and the fraction of
    frames whose hard decisions agree exactly after undoing the shift."""
    model.eval()
    tr = Trellis(code, device)
    g = torch.Generator(device=device).manual_seed(seed)
    u = torch.randint(0, 2, (batch, code.L, code.k), generator=g, device=device)
    c = tr.encode(u)
    y = (1 - 2 * c).float() + sigma_of(ebn0, code.R) * torch.randn(c.shape, generator=g, device=device)
    o1 = model(y)
    o2 = model(torch.roll(y, code.n, dims=1))
    o2b = torch.roll(o2, -code.n, dims=1)
    rel = ((o1 - o2b).abs().max() / o1.abs().mean().clamp_min(1e-12)).item()
    hd1 = TBDecoder.hard_decision(o1, y)
    hd2 = torch.roll(TBDecoder.hard_decision(o2, torch.roll(y, code.n, dims=1)), -code.n, dims=1)
    return dict(max_rel_output_diff=rel, frames_with_identical_decision=(hd1 == hd2).all(1).float().mean().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", required=True, choices=list(CODES))
    ap.add_argument("--tie", default="body", choices=["none", "body", "full"])
    ap.add_argument("--prior", default="dist", choices=["mask", "dist"])
    ap.add_argument("--pcm", default="square", choices=["square", "rect"])
    ap.add_argument("--d", type=int, default=None, help="embedding dimension (default 2N; fixed to 2N when tied)")
    ap.add_argument("--heads", type=int, default=None)
    ap.add_argument("--n-dec", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=1000)
    ap.add_argument("--batches-per-epoch", type=int, default=1000)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-min", type=float, default=1e-6)
    ap.add_argument("--train-ebn0", type=float, nargs="+", default=[2, 3, 4, 5, 6, 7])
    ap.add_argument("--eval-ebn0", type=float, nargs="+", default=[4, 5, 6])
    ap.add_argument("--eval-min-fe", type=int, default=100)
    ap.add_argument("--eval-min-frames", type=float, default=1e5)
    ap.add_argument("--eval-max-frames", type=float, default=2e7)
    ap.add_argument("--eval-every", type=int, default=100, help="quick intermediate evaluation every this many epochs")
    ap.add_argument("--time-budget-min", type=float, default=1e9, help="stop cleanly after this many minutes (resume later)")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--results", default="results/neural")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()

    t_start = time.time()
    dev = torch.device(a.device)
    torch.manual_seed(a.seed)
    torch.set_float32_matmul_precision("high")
    code = TBCode(a.code)
    model = TBDecoder(code, tie=a.tie, prior=a.prior, pcm=a.pcm, d=a.d, heads=a.heads, n_dec=a.n_dec).to(dev)
    name = run_name(a)
    rdir = os.path.join(a.out, name)
    os.makedirs(rdir, exist_ok=True); os.makedirs(a.results, exist_ok=True)
    logf = open(os.path.join(rdir, "log.txt"), "a")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs, eta_min=a.lr_min)
    gen = torch.Generator(device=dev).manual_seed(a.seed + 1)
    start, history = 0, []
    ck = os.path.join(rdir, "last.pt")
    if os.path.exists(ck):
        st = torch.load(ck, map_location=dev)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); sched.load_state_dict(st["sched"])
        start, history = st["epoch"], st.get("history", [])
        gen.manual_seed(a.seed + 1 + 1000003 * start)          # fresh, deterministic noise stream after a resume
        log(f"resumed {name} from epoch {start}")
    log(f"run {name}: [N,K]=[{code.N},{code.K}] states={code.S} P={model.P} d={model.d} heads={model.heads} "
        f"params={model.n_params():,} device={dev} epochs={a.epochs}x{a.batches_per_epoch}x{a.batch}")
    sigmas = torch.tensor([sigma_of(e, code.R) for e in a.train_ebn0], device=dev)

    finished = start >= a.epochs
    for ep in range(start, a.epochs):
        model.train()
        t0, tot, tot_ber = time.time(), 0.0, 0.0
        for _ in range(a.batches_per_epoch):
            loss, ber = train_batch(model, code, a.batch, sigmas, dev, gen)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item(); tot_ber += ber
        sched.step()
        ep_time = time.time() - t0
        log(f"epoch {ep+1}/{a.epochs} loss={tot/a.batches_per_epoch:.5e} train_ber={tot_ber/a.batches_per_epoch:.3e} "
            f"lr={sched.get_last_lr()[0]:.2e} time={ep_time:.1f}s")
        if a.eval_every and (ep + 1) % a.eval_every == 0 and ep + 1 < a.epochs:
            q = evaluate(model, code, a.eval_ebn0, dev, min_fe=50, min_frames=2e4, max_frames=2e5, log=log)
            history.append(dict(epoch=ep + 1, neg_ln_ber={k: v["neg_ln_ber"] for k, v in q.items()}))
        tmp = ck + ".tmp"
        torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                        epoch=ep + 1, history=history, args=vars(a)), tmp)
        os.replace(tmp, ck)
        finished = ep + 1 >= a.epochs
        if not finished and (time.time() - t_start + 2 * ep_time) / 60 > a.time_budget_min:
            log(f"time budget reached after epoch {ep+1}; resubmit the same command to continue")
            logf.close()
            raise SystemExit(3)                                # exit code 3 = "not finished, resubmit me"

    if finished:
        log("final evaluation (final-epoch model, random codewords)")
        res = evaluate(model, code, a.eval_ebn0, dev, a.eval_min_fe, a.eval_min_frames, a.eval_max_frames, log=log)
        eq = equivariance_gap(model, code, dev)
        log(f"group-shift equivariance: {eq}")
        out = dict(run=name, code=a.code, tie=a.tie, prior=a.prior, pcm=a.pcm, seed=a.seed, d=model.d, heads=model.heads,
                   params=model.n_params(), epochs=a.epochs, flops_per_frame=model.flops_per_frame(),
                   results=res, equivariance=eq, history=history)
        json.dump(out, open(os.path.join(a.results, name + ".json"), "w"), indent=1)
        log(f"wrote {os.path.join(a.results, name + '.json')}")


if __name__ == "__main__":
    main()
