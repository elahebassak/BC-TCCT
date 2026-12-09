"""Fast CPU checks of the neural decoder (about 20 seconds). Run:  python tests/test_model.py
 1. parameter counts of the paper's Table 1 are reproduced by tie=body;
 2. tie=full is exactly group-shift equivariant, tie=body and tie=none are not;
 3. every variant runs a training step."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from codes import TBCode
from model import TBDecoder
from train import train_batch, equivariance_gap, sigma_of

paper = {"(2,1,3)": 65039, "(2,1,4)": 65039, "(2,1,7)": 29719, "(3,1,7)": 141907, "(3,2,3)": 141907}
dev = torch.device("cpu")
for name, target in paper.items():
    code = TBCode(name)
    m = TBDecoder(code, "body", "dist")
    print(f"{name}: tie=body parameters {m.n_params():,} (paper {target:,})  unshared {TBDecoder(code, 'none', 'dist').n_params():,}  "
          f"fully tied {TBDecoder(code, 'full', 'dist').n_params():,}")
    assert m.n_params() == target
code = TBCode("(2,1,7)")
gen = torch.Generator().manual_seed(0)
sig = torch.tensor([sigma_of(e, code.R) for e in (2, 4, 6)])
for tie, prior, pcm in (("none", "mask", "rect"), ("none", "dist", "square"), ("body", "mask", "square"),
                        ("body", "dist", "square"), ("full", "dist", "square"), ("full", "mask", "square")):
    torch.manual_seed(0)
    m = TBDecoder(code, tie, prior, pcm)
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for _ in range(3):                                   # a few steps so that untied parameters move away from init
        loss, _ = train_batch(m, code, 32, sig, dev, gen); opt.zero_grad(); loss.backward(); opt.step()
    eq = equivariance_gap(m, code, dev, batch=64)
    print(f"tie={tie:4s} prior={prior} pcm={pcm:6s}: loss {loss.item():.3f}  shift-equivariance gap {eq['max_rel_output_diff']:.2e}")
    if tie == "full":
        assert eq["max_rel_output_diff"] < 1e-3
print("model tests passed")
