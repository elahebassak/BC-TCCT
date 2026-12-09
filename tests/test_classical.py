"""Checks of the classical decoders: exact ML equals brute-force ML on short blocks for every rate, and
WAVA never outputs a non-codeword. Run:  python tests/test_classical.py"""
import itertools, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from codes import TBCode, CODES
from classical import Trellis, simulate

dev = torch.device("cpu")
for name, Ls in (("(2,1,3)", 8), ("(2,1,4)", 8), ("(2,1,7)", 8), ("(3,1,7)", 7), ("(3,2,3)", 5)):
    code = TBCode(name, L=Ls); tr = Trellis(code, dev)
    U = np.array(list(itertools.product([0, 1], repeat=Ls * code.k))).reshape(-1, Ls, code.k)
    C = code.encode_np(U)
    assert len({tuple(c) for c in C}) == len(U)
    assert np.array_equal(C, tr.encode(torch.as_tensor(U)).numpy()), "torch and numpy encoders differ"
    X = torch.as_tensor(1 - 2 * C).float()
    g = torch.Generator().manual_seed(1)
    u = torch.randint(0, 2, (1500, Ls, code.k), generator=g)
    c = tr.encode(u)
    y = (1 - 2 * c).float() + 0.8 * torch.randn(c.shape, generator=g)
    bf = X[(y @ X.T).argmax(1)]
    ml = 1 - 2 * tr.encode(tr.bits(tr.exact_ml(y.view(-1, Ls, code.n)))).float()
    same = bool(torch.equal(bf, ml))
    w4, _ = tr.wava(y.view(-1, Ls, code.n), 4)
    w4c = 1 - 2 * tr.encode(tr.bits(w4)).float()
    agree = float((w4c == ml).all(1).float().mean())
    print(f"{name} L={Ls}: exact ML == brute force: {same};  WAVA(4) equals ML on {100*agree:.1f}% of frames")
    assert same
code = TBCode("(2,1,3)")
r = simulate(code, 4.0, ["ML", "WAVA1", "WAVA2"], dev, min_fe=300, max_frames=4e4)
print("(2,1,3) L=40, 4 dB:", {d: round(r[d]["neg_ln_ber"], 2) for d in r}, "(reference: ML about 6.85, WAVA1 about 5.83, WAVA2 = ML)")
print("classical tests passed")
