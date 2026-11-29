# Provenance: generates theta_table.tsv, vectors256.tsv and ghash_vectors.tsv in this directory (our own values; no third-party source).
# Run: sage poly256.sage <dir>. It writes theta_table.txt, vectors256.txt and ghash_vectors.txt; the .tsv files here are those outputs, renamed.
# Constants for Poly256 = Poly64[y]/(q(y)), Poly64 = GF(2)[x]/(x^64 + x^4 + x^3 + x + 1),
# and the embedding of GHASH GF(2)[t]/(t^128 + t^7 + t^2 + t + 1) into it.
import sys
R2.<x> = GF(2)[]
p64 = x^64 + x^4 + x^3 + x + 1
assert p64.is_irreducible()
F64.<a> = GF(2^64, modulus=p64)
def to_int64(e):
    return sum(int(c) << i for i, c in enumerate(e.polynomial().list()))
def from_int64(v):
    return sum(((v >> i) & 1) * a^i for i in range(64))
S.<y> = F64[]
cands = []
shapes = [
    ("y4+y3+c", lambda c: y^4 + y^3 + c),
    ("y4+y2+y+c", lambda c: y^4 + y^2 + y + c),
    ("y4+y3+y2+c", lambda c: y^4 + y^3 + y^2 + c),
    ("y4+y3+y+c", lambda c: y^4 + y^3 + y + c),
    ("y4+c*y+1", lambda c: y^4 + c*y + 1),
    ("y4+y+c", lambda c: y^4 + y + c),
]
for k in range(2, 64):
    c = from_int64(k)
    for name, f in shapes:
        q = f(c)
        if q.is_irreducible():
            cands.append((name, k, q))
    if len(cands) >= 6:
        break
print("irreducible candidates:", [(s, hex(c)) for s, c, _ in cands])
shape, cval, q = cands[0]
print("chosen", shape, hex(cval))
K.<z> = F64.extension(q)  # z = y
def coords(e):
    # e as a polynomial in z over F64 (degree < 4)
    poly = e.polynomial() if hasattr(e, 'polynomial') else e.lift()
    lst = list(poly) + [0] * 4
    return [to_int64(F64(lst[i])) for i in range(4)]
# Check that K is a field of order 2^256 and find a generator
order = 2^256 - 1
fac = factor(order)
def is_gen(g):
    return all(g^(order // p) != 1 for p, _ in fac)
gen = None
for t0 in range(0, 64):
    for t1 in range(1, 4):
        g = from_int64(t0) + from_int64(t1) * z
        if is_gen(g):
            gen = g; break
    if gen is not None: break
print("generator coords", [hex(v) for v in coords(gen)])
# Frobenius y -> y^(2^64): coordinates of z^(2^64 * i)
frob = [coords(z^(i * 2^64)) for i in range(4)]
print("frobenius rows (image of y^i)", [[hex(v) for v in r] for r in frob])
# GHASH root theta in K
T.<t> = GF(2)[]
m = t^128 + t^7 + t^2 + t + 1
assert m.is_irreducible()
mK = m.change_ring(K)
roots = mK.roots(multiplicities=False)
theta = min(roots, key=lambda r: coords(r))
print("theta coords", [hex(v) for v in coords(theta)])
# Table theta^j, j = 0..127
table = [coords(theta^j) for j in range(128)]
with open(sys.argv[1] + "/theta_table.txt", "w") as fh:
    for row in table:
        fh.write(" ".join("%016x" % v for v in row) + "\n")
# Test vectors: random a, b, a*b, a^-1, and a GHASH element and its image
set_random_seed(5716)
with open(sys.argv[1] + "/vectors256.txt", "w") as fh:
    for _ in range(8):
        e1 = K.random_element(); e2 = K.random_element()
        fh.write(" ".join("%016x" % v for v in coords(e1) + coords(e2) + coords(e1 * e2) + coords(e1^-1)) + "\n")
G.<u> = GF(2^128, modulus=m)
with open(sys.argv[1] + "/ghash_vectors.txt", "w") as fh:
    for _ in range(8):
        g1 = G.random_element(); g2 = G.random_element()
        def gi(e): return sum(int(c) << i for i, c in enumerate(e.polynomial().list()))
        def emb(e): return sum((theta^i) * int(c) for i, c in enumerate(e.polynomial().list()))
        assert emb(g1) * emb(g2) == emb(g1 * g2)
        fh.write("%032x %032x %s\n" % (gi(g1), gi(g1 * g2), " ".join("%016x" % v for v in coords(emb(g1)))))
print("q", q)
