"""Syndrome-based Transformer decoder for tail-biting convolutional codes with optional
block-circulant (stride-n) parameter tying.

Variants (argument `tie`)
-------------------------
none : unconstrained decoder, every matrix learned independently (the "full" model of Table 1).
body : the BC-TCCT of the paper: embedding, all attention projections and both feed-forward matrices
       (and their biases) are reconstructed from 2n representative rows by the stride-n operator sc_n.
       LayerNorm gains, the d -> 1 projection and the 2N -> N output head stay untied; attention heads
       are contiguous slices of the d dimensions.
full : exactly group-shift-equivariant decoder: as `body`, and in addition LayerNorm gains/biases are
       shared along shift orbits, the d -> 1 projection and the output head are tied, and attention
       heads are unions of shift orbits of the feature dimensions (so the number of heads must divide
       2n).  For this variant shifting the received word by one trellis section shifts the output by
       one section, exactly (see evaluate.py --equivariance).

Attention prior (argument `prior`)
----------------------------------
mask : ECCT binary mask derived from the parity-check matrix.
dist : softmax(QK^T/sqrt(d_k)) * Psi with Psi_pq = MLP(Tanner distance(p, q)), a 1-32-1 ReLU MLP per
       layer (97 parameters), distances taken on the wrapped Tanner graph.

Layout of the P tokens and of the d = P feature dimensions (square PCM): first the N variable nodes in
codeword order (section t, stream j) -> t*n + j, then the N check nodes (section t, check i) -> N + t*n + i.
The group shift moves every node to the next section inside its own segment.
"""
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- layouts and sc_n
class Layout:
    """A list of segments (size, section_size); all segments contain the same number L of sections."""

    def __init__(self, segments):
        self.segments = [(int(s), int(q)) for s, q in segments]
        self.size = sum(s for s, _ in self.segments)
        Ls = {s // q for s, q in self.segments}
        assert len(Ls) == 1 and all(s % q == 0 for s, q in self.segments)
        self.L = Ls.pop()
        seg, sec, rr, base, sz, q_, rep, r0, b0 = [], [], [], [], [], [], [], 0, 0
        for si, (s, q) in enumerate(self.segments):
            off = np.arange(s)
            seg.append(np.full(s, si)); sec.append(off // q); rr.append(off % q)
            base.append(np.full(s, b0)); sz.append(np.full(s, s)); q_.append(np.full(s, q))
            rep.append(r0 + off % q)
            r0 += q; b0 += s
        self.sec = np.concatenate(sec); self.base = np.concatenate(base)
        self.segsize = np.concatenate(sz); self.q = np.concatenate(q_)
        self.rep = np.concatenate(rep)          # orbit (representative) index of every position
        self.n_rep = r0
        self.off = np.arange(self.size) - self.base

    def scaled(self, m):
        return Layout([(s * m, q * m) for s, q in self.segments])


def tie_index(out_l, in_l):
    """Index tensor idx (O, I) such that W = W_rep.reshape(-1)[idx] is the matrix whose row a in section t
    equals representative row rep(a) rolled by t sections inside every input segment:
        W[a, b] = W_rep[rep(a), shift_{-t}(b)]."""
    assert out_l.L == in_l.L
    t = out_l.sec[:, None]                                                   # (O, 1)
    shifted = in_l.base[None, :] + (in_l.off[None, :] - t * in_l.q[None, :]) % in_l.segsize[None, :]
    return torch.as_tensor(out_l.rep[:, None] * in_l.size + shifted, dtype=torch.long)


class TiedLinear(nn.Module):
    """Linear map whose (out, in) weight is reconstructed from out_layout.n_rep representative rows."""

    def __init__(self, in_l, out_l, bias=True):
        super().__init__()
        self.in_f, self.out_f = in_l.size, out_l.size
        self.register_buffer("idx", tie_index(out_l, in_l), persistent=False)
        self.register_buffer("bidx", torch.as_tensor(out_l.rep, dtype=torch.long), persistent=False)
        self.weight_rep = nn.Parameter(torch.empty(out_l.n_rep, in_l.size))
        bound = math.sqrt(6.0 / (self.in_f + self.out_f))                    # Xavier bound of the full matrix
        nn.init.uniform_(self.weight_rep, -bound, bound)
        self.bias_rep = nn.Parameter(torch.zeros(out_l.n_rep)) if bias else None

    def weight(self):
        return self.weight_rep.reshape(-1)[self.idx]

    def forward(self, x):
        b = self.bias_rep[self.bidx] if self.bias_rep is not None else None
        return F.linear(x, self.weight(), b)


class OrbitLinear(nn.Module):
    """d -> 1 projection whose weight is constant along shift orbits (invariant read-out)."""

    def __init__(self, in_l):
        super().__init__()
        self.register_buffer("ridx", torch.as_tensor(in_l.rep, dtype=torch.long), persistent=False)
        self.weight_rep = nn.Parameter(torch.empty(in_l.n_rep))
        bound = math.sqrt(6.0 / (in_l.size + 1))
        nn.init.uniform_(self.weight_rep, -bound, bound)
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x @ self.weight_rep[self.ridx].unsqueeze(-1) + self.bias


class OrbitLayerNorm(nn.Module):
    """LayerNorm whose gain and bias are shared along shift orbits of the feature dimensions."""

    def __init__(self, layout, eps=1e-5):
        super().__init__()
        self.d, self.eps = layout.size, eps
        self.register_buffer("ridx", torch.as_tensor(layout.rep, dtype=torch.long), persistent=False)
        self.gain_rep = nn.Parameter(torch.ones(layout.n_rep))
        self.bias_rep = nn.Parameter(torch.zeros(layout.n_rep))

    def forward(self, x):
        return F.layer_norm(x, (self.d,), self.gain_rep[self.ridx], self.bias_rep[self.ridx], self.eps)


# ----------------------------------------------------------------------------- decoder
class Attention(nn.Module):
    def __init__(self, d, h, make_linear, head_perm=None):
        super().__init__()
        assert d % h == 0
        self.d, self.h, self.dk = d, h, d // h
        self.q, self.k, self.v, self.o = make_linear(), make_linear(), make_linear(), make_linear()
        if head_perm is not None:
            self.register_buffer("perm", head_perm, persistent=False)
            self.register_buffer("inv", torch.argsort(head_perm), persistent=False)
        else:
            self.perm = None

    def _split(self, x):
        if self.perm is not None:
            x = x[..., self.perm]
        B, P, _ = x.shape
        return x.view(B, P, self.h, self.dk).transpose(1, 2)                 # (B, h, P, dk)

    def forward(self, x, mask=None, psi=None):
        q, k, v = self._split(self.q(x)), self._split(self.k(x)), self._split(self.v(x))
        s = q @ k.transpose(-1, -2) / math.sqrt(self.dk)
        if mask is not None:
            s = s.masked_fill(mask, -1e9)
        p = s.softmax(-1)
        if psi is not None:
            p = p * psi
        out = (p @ v).transpose(1, 2).reshape(x.shape[0], x.shape[1], self.d)
        if self.perm is not None:
            out = out[..., self.inv]
        return self.o(out)


class Layer(nn.Module):
    def __init__(self, d, h, make_dd, make_up, make_down, make_norm, head_perm, use_prior_mlp):
        super().__init__()
        self.norm1, self.norm2 = make_norm(), make_norm()
        self.attn = Attention(d, h, make_dd, head_perm)
        self.ff1, self.ff2 = make_up(), make_down()
        self.prior = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, 1)) if use_prior_mlp else None

    def forward(self, x, mask, dvals, dinv):
        psi = None
        if self.prior is not None:
            psi = self.prior(dvals.unsqueeze(-1)).squeeze(-1)[dinv]           # (P, P)
        x = x + self.attn(self.norm1(x), mask, psi)
        return x + self.ff2(F.gelu(self.ff1(self.norm2(x))))


class TBDecoder(nn.Module):
    def __init__(self, code, tie="body", prior="dist", pcm="square", d=None, heads=None, n_dec=6):
        super().__init__()
        assert tie in ("none", "body", "full") and prior in ("mask", "dist") and pcm in ("square", "rect")
        self.code_name, self.tie, self.prior_kind, self.pcm_kind, self.n_dec = code.name, tie, prior, pcm, n_dec
        H = code.pcm(pcm)
        r, N = H.shape
        self.N, self.P, n, L = N, N + r, code.n, code.L
        self.n, self.L = n, L
        tok = Layout([(N, n), (r, r // L)])
        if tie != "none":
            assert pcm == "square", "block-circulant tying is defined for the square wrapped PCM"
            assert d in (None, self.P), "tying uses the canonical embedding dimension d = 2N"
            d = self.P
        d = d or self.P
        self.d = d
        if heads is None:
            heads = 2 * n if tie == "full" else 8
        if tie == "full":
            assert (2 * n) % heads == 0, f"tie=full needs a number of heads dividing 2n = {2*n}"
        while d % heads:
            heads -= 1
        self.heads = heads
        feat, hid = tok, tok.scaled(4)
        self.register_buffer("H", torch.as_tensor(H, dtype=torch.float32), persistent=False)

        head_perm = None
        if tie == "full":                         # heads = unions of shift orbits of the feature dimensions
            order = np.lexsort((feat.sec, feat.rep, feat.rep % heads))
            head_perm = torch.as_tensor(order, dtype=torch.long)

        if tie == "none":
            make_dd = lambda: nn.Linear(d, d)
            make_up = lambda: nn.Linear(d, 4 * d)
            make_down = lambda: nn.Linear(4 * d, d)
            self.embed = nn.Parameter(torch.empty(self.P, d))
            nn.init.xavier_uniform_(self.embed)
        else:
            make_dd = lambda: TiedLinear(feat, feat)
            make_up = lambda: TiedLinear(feat, hid)
            make_down = lambda: TiedLinear(hid, feat)
            self.embed_rep = nn.Parameter(torch.empty(tok.n_rep, d))
            bound = math.sqrt(6.0 / (self.P + d))
            nn.init.uniform_(self.embed_rep, -bound, bound)
            self.register_buffer("embed_idx", tie_index(tok, feat), persistent=False)
        make_norm = (lambda: OrbitLayerNorm(feat)) if tie == "full" else (lambda: nn.LayerNorm(d))

        self.layers = nn.ModuleList([Layer(d, heads, make_dd, make_up, make_down, make_norm, head_perm, prior == "dist")
                                     for _ in range(n_dec)])
        self.norm_mid, self.norm_out = make_norm(), make_norm()
        if tie == "full":
            self.to_scalar = OrbitLinear(feat)
            self.head = TiedLinear(tok, Layout([(N, n)]))
        else:
            self.to_scalar = nn.Linear(d, 1)
            self.head = nn.Linear(self.P, N)
        for name, p in self.named_parameters():                              # ECCT-style init of untied matrices
            if p.dim() > 1 and ".prior." not in name and not name.endswith("_rep") and name != "embed":
                nn.init.xavier_uniform_(p)

        if prior == "mask":
            self.register_buffer("mask", torch.as_tensor(code.ecct_mask(pcm)), persistent=False)
            self.dvals = self.dinv = None
        else:
            dist = code.tanner_distance(pcm)
            vals, inv = np.unique(dist, return_inverse=True)
            self.mask = None
            self.register_buffer("dvals", torch.as_tensor(vals, dtype=torch.float32), persistent=False)
            self.register_buffer("dinv", torch.as_tensor(inv.reshape(dist.shape), dtype=torch.long), persistent=False)

    def embedding(self):
        return self.embed if self.tie == "none" else self.embed_rep.reshape(-1)[self.embed_idx]

    def syndrome(self, y):
        """+-1 syndrome of the hard decision of y under the decoder's PCM."""
        hard = (y < 0).float()
        return 1 - 2 * ((hard @ self.H.T) % 2)

    def forward(self, y):
        """y: (B, N) received values.  Returns the prediction of the multiplicative noise (B, N):
        out > 0 means "no sign flip", so the estimated codeword bit is 1 iff out * sign(y) < 0 (as in ECCT)."""
        tokens = torch.cat([y.abs(), self.syndrome(y)], dim=-1)               # (B, P)
        x = tokens.unsqueeze(-1) * self.embedding().unsqueeze(0)              # (B, P, d)
        for i, layer in enumerate(self.layers):
            x = layer(x, self.mask, self.dvals, self.dinv)
            if i + 1 == self.n_dec // 2 and self.n_dec > 1:
                x = self.norm_mid(x)
        x = self.norm_out(x)
        return self.head(self.to_scalar(x).squeeze(-1))

    @staticmethod
    def hard_decision(out, y):
        return (out * torch.sign(y) < 0).long()                               # estimated codeword bits

    def n_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def flops_per_frame(self):
        """Multiply-add count of one forward pass (attention projections, score and mixing products,
        feed-forward), counting one multiply-add as 2 FLOPs."""
        P, d = self.P, self.d
        per_layer = 2 * (4 * P * d * d) + 2 * (2 * P * P * d) + 2 * (8 * P * d * d)
        return self.n_dec * per_layer + 2 * P * d + 2 * P * self.N
