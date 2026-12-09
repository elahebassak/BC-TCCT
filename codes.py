"""Tail-biting convolutional codes: trellis tables, encoder, wrapped (block-circulant)
parity-check matrices, Tanner-graph distances and ECCT masks.

Conventions
-----------
* A code is given by a k x n list of octal generators. Within row i all generators
  are read with the same width mem_i + 1, leftmost bit = coefficient of D^0
  (the usual convention: 7 = 1 + D + D^2, 5 = 1 + D^2, 133 = 1 + D^2 + D^3 + D^5 + D^6).
* A codeword is indexed (section t, stream j) -> position t*n + j, t = 0..L-1.
* BPSK maps bit b to 1 - 2b; E_b/N_0 uses the rate R = k/n.
"""
import itertools
import numpy as np

CODES = {
    # name        generators (octal, k x n)                  L
    "(2,1,3)": ([[0o7, 0o5]], 40),
    "(2,1,4)": ([[0o17, 0o15]], 40),
    "(2,1,7)": ([[0o133, 0o171]], 20),            # IEEE 802.11 generators
    "(3,1,7)": ([[0o133, 0o171, 0o165]], 40),     # LTE generators, PBCH length
    "(3,2,3)": ([[0o7, 0o5, 0], [0, 0o7, 0o5]], 40),
}


# ----------------------------------------------------------------------------- GF(2) helpers
def gf2_rank(A):
    A = (np.array(A, dtype=np.uint8) & 1).copy()
    r = 0
    rows, cols = A.shape
    for c in range(cols):
        piv = np.nonzero(A[r:, c])[0]
        if piv.size == 0:
            continue
        p = r + piv[0]
        if p != r:
            A[[r, p]] = A[[p, r]]
        mask = A[:, c].astype(bool)
        mask[r] = False
        A[mask] ^= A[r]
        r += 1
        if r == rows:
            break
    return r


def pmul(a, b):
    """Product of two GF(2) polynomials given as 0/1 coefficient arrays (index = power of D)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros(1, dtype=np.int64)
    return np.convolve(np.asarray(a, dtype=np.int64), np.asarray(b, dtype=np.int64)) % 2


def padd(a, b):
    m = max(len(a), len(b))
    out = np.zeros(m, dtype=np.int64)
    out[: len(a)] ^= np.asarray(a, dtype=np.int64)
    out[: len(b)] ^= np.asarray(b, dtype=np.int64)
    return out


def ptrim(a):
    a = np.asarray(a, dtype=np.int64)
    nz = np.nonzero(a)[0]
    return a[: nz[-1] + 1] if nz.size else np.zeros(1, dtype=np.int64)


def pdet(M):
    """Determinant of a square matrix of GF(2) polynomials (Leibniz expansion, small sizes)."""
    k = len(M)
    if k == 1:
        return ptrim(M[0][0])
    det = np.zeros(1, dtype=np.int64)
    for perm in itertools.permutations(range(k)):
        term = np.ones(1, dtype=np.int64)
        for r in range(k):
            term = pmul(term, M[r][perm[r]])
        det = padd(det, term)
    return ptrim(det)


# ----------------------------------------------------------------------------- the code object
class TBCode:
    def __init__(self, name=None, generators=None, L=None):
        if name is not None:
            generators, L0 = CODES[name]
            L = L0 if L is None else L
        self.name = name or str(generators)
        self.G = generators
        self.k, self.n, self.L = len(generators), len(generators[0]), L
        self.N, self.K = self.n * L, self.k * L
        self.R = self.k / self.n
        self.mem = [max(int(g).bit_length() for g in row) - 1 for row in generators]
        self.M = sum(self.mem)                      # total encoder memory (= k*m for equal memories)
        self.S = 1 << self.M                        # trellis states
        self.U = 1 << self.k                        # branches per state
        assert L >= max(self.mem), "tail-biting needs L >= memory"
        self._trellis()
        self.gpoly = [[self._poly(g, self.mem[i]) for g in row] for i, row in enumerate(generators)]
        self.hpoly = self._syndrome_former()        # (n-k) x n polynomials
        self.H_rect = self._wrap(self.hpoly)        # (n-k)L x nL, block-circulant
        self.H_square = self._wrap(self._square_rows())  # nL x nL, block-circulant with n x n blocks
        self._verify()

    # ---- polynomials
    @staticmethod
    def _poly(g, mem):
        return np.array([(int(g) >> (mem - d)) & 1 for d in range(mem + 1)], dtype=np.int64)

    def _syndrome_former(self):
        n, k = self.n, self.k
        g = self.gpoly
        if k == 1:
            # rows h^(i) = g_i * e_p + g_p * e_i for a pivot stream p; pick the pivot giving full rank
            for p in range(n):
                rows = []
                for i in range(n):
                    if i == p:
                        continue
                    row = [np.zeros(1, dtype=np.int64) for _ in range(n)]
                    row[p] = ptrim(g[0][i])
                    row[i] = ptrim(g[0][p])
                    rows.append(row)
                if gf2_rank(self._wrap(rows)) == self.N - self.K:
                    return rows
            raise RuntimeError("no full-rank local syndrome former found")
        if k == n - 1:
            row = []
            for j in range(n):
                cols = [c for c in range(n) if c != j]
                row.append(pdet([[g[r][c] for c in cols] for r in range(k)]))
            return [row]
        raise NotImplementedError("syndrome former implemented for k = 1 and k = n - 1")

    def _square_rows(self):
        """Complete the (n-k) check polynomials per section to n by adjoining k further dual-code
        rows with local support: (1 + D^q) * h^(r).  All rows are then repeated at every section,
        which gives a square block-circulant PCM with the same row space (same code, same syndrome
        information).  Any other completion with local support and the same row space can be used."""
        rows = [list(r) for r in self.hpoly]
        r0 = self.n - self.k
        for e in range(self.k):
            base = self.hpoly[e % r0]
            q = 1 + e // r0
            mult = np.zeros(q + 1, dtype=np.int64)
            mult[0] = 1
            mult[q] = 1
            rows.append([ptrim(pmul(mult, h)) if np.any(h) else np.zeros(1, dtype=np.int64) for h in base])
        return rows

    def _wrap(self, rows):
        """Rows: list of length-n lists of polynomials.  Returns the wrapped PCM with one copy of every
        row per section: check (t, i) involves bit (t - d mod L, j) whenever coefficient d of h_ij is 1."""
        r = len(rows)
        H = np.zeros((r * self.L, self.N), dtype=np.uint8)
        for t in range(self.L):
            for i, row in enumerate(rows):
                for j in range(self.n):
                    for d in np.nonzero(row[j])[0]:
                        H[t * r + i, ((t - d) % self.L) * self.n + j] ^= 1
        return H

    # ---- trellis
    def _trellis(self):
        S, U, k, n = self.S, self.U, self.k, self.n
        offs = np.concatenate([[0], np.cumsum(self.mem)[:-1]]).astype(int)
        self.offs = offs
        self.NXT = np.zeros((S, U), dtype=np.int64)
        self.OUT = np.zeros((S, U, n), dtype=np.int64)
        for s in range(S):
            for u in range(U):
                ns, regs = 0, []
                for i in range(k):
                    mi = self.mem[i]
                    field = (s >> offs[i]) & ((1 << mi) - 1)
                    ui = (u >> i) & 1
                    regs.append((ui << mi) | field)           # MSB = current input (D^0)
                    nf = ((ui << (mi - 1)) | (field >> 1)) if mi > 0 else 0
                    ns |= nf << offs[i]
                self.NXT[s, u] = ns
                for j in range(n):
                    b = 0
                    for i in range(k):
                        b ^= bin(regs[i] & int(self.G[i][j])).count("1") & 1
                    self.OUT[s, u, j] = b
        self.PRED_S = np.zeros((S, U), dtype=np.int64)        # predecessor state of branch c into state s
        self.PRED_U = np.zeros((S, U), dtype=np.int64)        # input label of that branch
        cnt = np.zeros(S, dtype=int)
        for ps in range(S):
            for u in range(U):
                ns = self.NXT[ps, u]
                self.PRED_S[ns, cnt[ns]] = ps
                self.PRED_U[ns, cnt[ns]] = u
                cnt[ns] += 1
        assert np.all(cnt == U)

    def encode_np(self, ubits):
        """ubits: (B, L, k) in {0,1} -> codeword bits (B, L*n).  Tail-biting: the start state is set by
        the last mem_i inputs of every stream."""
        ubits = np.asarray(ubits, dtype=np.int64)
        B = ubits.shape[0]
        s = np.zeros(B, dtype=np.int64)
        for i in range(self.k):
            for d in range(1, self.mem[i] + 1):
                s |= ubits[:, self.L - d, i] << (self.offs[i] + self.mem[i] - d)
        uidx = (ubits * (1 << np.arange(self.k))).sum(-1)
        v = np.zeros((B, self.L, self.n), dtype=np.int64)
        for t in range(self.L):
            v[:, t] = self.OUT[s, uidx[:, t]]
            s = self.NXT[s, uidx[:, t]]
        return v.reshape(B, self.N)

    def _verify(self):
        rng = np.random.default_rng(0)
        c = self.encode_np(rng.integers(0, 2, (64, self.L, self.k)))
        for H, nm in ((self.H_rect, "rect"), (self.H_square, "square")):
            assert not np.any((c @ H.T) % 2), f"{nm} PCM is not orthogonal to the code"
            assert gf2_rank(H) == self.N - self.K, f"{nm} PCM has wrong rank"
        assert self.H_square.shape == (self.N, self.N)
        # block-circulant: shifting rows by one section and columns by n leaves H unchanged
        Hs = self.H_square
        assert np.array_equal(np.roll(np.roll(Hs, self.n, axis=0), self.n, axis=1), Hs)
        # quasi-cyclic: the group shift of a codeword is a codeword
        assert not np.any((np.roll(c, self.n, axis=1) @ self.H_rect.T) % 2)

    # ---- graph quantities used by the neural decoders
    def pcm(self, kind):
        return self.H_square if kind == "square" else self.H_rect

    def ecct_mask(self, kind):
        """Boolean (P, P) matrix, True = attention NOT allowed (ECCT construction)."""
        H = self.pcm(kind)
        r, N = H.shape
        P = N + r
        m = np.eye(P, dtype=np.int64)
        for i in range(r):
            idx = np.nonzero(H[i])[0]
            m[np.ix_(idx, idx)] += 1
            m[N + i, idx] += 1
            m[idx, N + i] += 1
        return ~(m > 0)

    def tanner_distance(self, kind):
        """(P, P) integer breadth-first-search distances on the (wrapped) Tanner graph; token p < N is
        variable node p, token N + i is check node i.  Unreachable pairs get max + 1."""
        H = self.pcm(kind).astype(bool)
        r, N = H.shape
        P = N + r
        A = np.zeros((P, P), dtype=bool)
        A[:N, N:] = H.T
        A[N:, :N] = H
        dist = np.full((P, P), -1, dtype=np.int64)
        np.fill_diagonal(dist, 0)
        reach = np.eye(P, dtype=bool)
        frontier = np.eye(P, dtype=bool)
        d = 0
        while frontier.any():
            d += 1
            nxt = (frontier.astype(np.int64) @ A.astype(np.int64) > 0) & ~reach
            dist[nxt] = d
            reach |= nxt
            frontier = nxt
        dist[dist < 0] = dist.max() + 1
        return dist


if __name__ == "__main__":
    for nm in CODES:
        c = TBCode(nm)
        print(f"{nm}: [N,K]=[{c.N},{c.K}] states={c.S} rect PCM {c.H_rect.shape} square PCM {c.H_square.shape} "
              f"row weights {sorted(set(c.H_square.sum(1).tolist()))} max Tanner distance {c.tanner_distance('square').max()}")
