"""Typed bit/word DAG and dual-field sparse R1CS for the T72 packed CPU candidate.

Builder module (T72). Self-contained: it imports
no v1, oracle or datapath code. Nothing here is a proof or admission.

Model
-----
* Every column of the shared witness z is ONE BIT. Column 0 is the constant 1.
  Columns are wires with a stable id (creation order), a unique name and an
  ownership kind: const | public | direct | virtual. Derived values have no
  column at all (see below).
* A ``Bit`` is a frozenset of column ids read as their F2 sum (a linear form).
  XOR/NOT/constants are set operations: these *derived* values create neither
  columns nor rows (constant folding is exact symmetric difference).
* ``Word`` is a typed tuple of Bits (bit 0 first) with slicing/concat/xor.
* ``prod(a, b, name, offset)`` allocates one direct auxiliary column
  p = a*b + offset and one F2 row  (a)*(b) = (p + offset). Folding: a or b == 0,
  a or b == 1, a == b, a == b+1 never allocate. Identical products are CSE'd.
* ``define(name, guard, x, offset)`` allocates a direct word w with
  w_k = guard*x_k + offset_k, and ``require(guard, x, y)`` adds g*x_k = y_k.
  Both add members to the packed group of that guard. ``emit`` packs at most 128
  members into one F_{2^128} row

        (g) * (sum_k beta_k x_k) = (sum_k beta_k y_k),      beta_k = X^k = 1<<k

  in F_2[X]/(X^128+X^7+X^2+X+1), bit i = coefficient of X^i (the existing
  jolt-algebra/src/binary/f128.rs convention). Guard coefficients are 1. All of
  g, x_k, y_k evaluate to bits at Boolean witness points and the beta_k are
  F2-linearly independent, so the row holds iff g*x_k = y_k for every k. This
  is the only use of F_{2^128}: no integer arithmetic and no multiplicative
  embedding of any other field is assumed.
* Every row is a genuine product of two linear forms: degree 2.

API used by datapath.py and by the parent's independent tests
------------------------------------------------------------
Circuit(name).word(name, width, kind, owner) -> Word of fresh input columns
Circuit.prod / define / require / claim
Circuit.emit() -> dict(matrices F2/F128 as sparse rows, wires, segments, counts)
Circuit.liveness() -> dict(dead_direct, unconstrained_direct, unread_virtual, ...)
Circuit.inputs_from({segment_name: int}) -> {column: bit}
Circuit.solve(inputs) -> z (list of bits; evaluates definitions in DAG order)
check_f2(emitted, z) / check_f128(emitted, z) -> list of failing row indices,
    evaluated DIRECTLY from the emitted sparse rows (no use of definitions).
gf128_mul(a, b) -> product in the field above.
"""
from collections import Counter

ONE = 0
ZERO = frozenset()
ONE_F = frozenset((ONE,))
PACK = 128
POLY_LOW = 0x87  # X^128 = X^7 + X^2 + X + 1
KINDS = ("const", "public", "direct", "virtual")


def form(value):
    """Normalize a Bit: frozenset of columns, or the ints 0/1."""
    if isinstance(value, frozenset):
        return value
    if type(value) is int and value in (0, 1):
        return ONE_F if value else ZERO
    raise TypeError("a Bit is a frozenset of column ids or the int 0/1")


def xor(*items):
    out = ZERO
    for item in items:
        out = out ^ form(item)
    return out


class Word(tuple):
    """Typed little-endian word of linear-form bits."""

    def __new__(cls, bits=()):
        return super().__new__(cls, tuple(form(b) for b in bits))

    def __getitem__(self, index):
        item = tuple.__getitem__(self, index)
        return Word(item) if isinstance(index, slice) else item

    def __add__(self, other):  # concatenation, low word first
        return Word(tuple(self) + tuple(other))

    def __xor__(self, other):
        if len(self) != len(other):
            raise ValueError("word width mismatch")
        return Word(a ^ b for a, b in zip(self, other))

    @property
    def width(self):
        return len(self)


def zeros(width):
    return Word([ZERO] * width)


def const(value, width):
    return Word(ONE_F if (value >> i) & 1 else ZERO for i in range(width))


def zext(word, width):
    return word + zeros(width - len(word))


def sext(word, bits, width):
    """Unconditional sign extension of word[:bits] to ``width`` (linear, free)."""
    return word[:bits] + Word([word[bits - 1]] * (width - bits))


def gf128_mul(a, b):
    if not (0 <= a < 1 << 128 and 0 <= b < 1 << 128):
        raise ValueError("F_2^128 element out of range")
    result = 0
    while b:
        if b & 1:
            result ^= a
        b >>= 1
        a <<= 1
        if a >> 128:
            a ^= (1 << 128) | POLY_LOW
    return result


class Circuit:
    def __init__(self, name):
        self.name = name
        self.wires = [dict(id=0, name="one", kind="const", owner="public", segment="one", bit=0)]
        self.segments = {"one": dict(kind="const", owner="public", ids=[0])}
        self.f2 = []          # (A, B, C, label)
        self.groups = {}      # guard Bit -> [(label, [(x, y), ...])] in insertion order
        self.defs = []        # (column, A, B, offset): value = A*B + offset, DAG order
        self.selector_defs = {}  # column -> [(guard, source LC)]; no hidden columns
        self.defined = set()
        self.vdefs = {}     # virtual-defined column -> definition (base definition layers)
        self.claims = []      # external (non-R1CS) readers of direct columns
        self.folded = Counter()
        self._cse = {}

    # ---- wires -------------------------------------------------------------
    def word(self, name, width, kind, owner):
        if kind not in KINDS[1:]:
            raise ValueError("input kind must be public, direct or virtual")
        if name in self.segments:
            raise ValueError(f"duplicate segment {name}")
        ids = []
        for bit in range(width):
            ids.append(len(self.wires))
            self.wires.append(dict(id=ids[-1], name=f"{name}[{bit}]" if width > 1 else name,
                                   kind=kind, owner=owner, segment=name, bit=bit))
        self.segments[name] = dict(kind=kind, owner=owner, ids=ids)
        return Word(frozenset((i,)) for i in ids)

    # ---- primitives --------------------------------------------------------
    def prod(self, a, b, name, offset=ZERO, owner="aux"):
        a, b, offset = form(a), form(b), form(offset)
        if not a or not b:
            self.folded["product_zero"] += 1
            return offset
        if a == ONE_F or b == ONE_F or a == b:
            self.folded["product_linear"] += 1
            return (b if a == ONE_F else a) ^ offset
        if a ^ b == ONE_F:
            self.folded["product_complement"] += 1
            return offset
        key = tuple(sorted((tuple(sorted(a)), tuple(sorted(b)))))
        if key in self._cse:
            self.folded["product_cse"] += 1
            column, old = self._cse[key]
            return frozenset((column,)) ^ old ^ offset
        (column,) = self.segments_ids(self.word(name, 1, "direct", owner))
        self._cse[key] = (column, offset)
        self.defs.append((column, a, b, offset))
        self.defined.add(column)
        self.f2.append((a, b, frozenset((column,)) ^ offset, name))
        return frozenset((column,))

    @staticmethod
    def segments_ids(word):
        out = []
        for bit in word:
            if len(bit) != 1:
                raise ValueError("expected single-column bits")
            out.append(next(iter(bit)))
        return out

    def define(self, name, guard, x, offset=None, owner="aux"):
        guard, x = form(guard), Word(x)
        offset = zeros(len(x)) if offset is None else Word(offset)
        if len(offset) != len(x):
            raise ValueError("offset width mismatch")
        w = self.word(name, len(x), "direct", owner)
        members = []
        for k, column in enumerate(self.segments[name]["ids"]):
            self.defs.append((column, guard, x[k], offset[k]))
            self.defined.add(column)
            if guard:
                members.append((x[k], w[k] ^ offset[k]))
            else:  # constant-zero guard: the column is the (constrained) offset
                members.append((offset[k], w[k]))
        self._group(guard or ONE_F, f"define:{name}", members)
        return w

    def require(self, guard, x, y, label):
        guard, x, y = form(guard), Word(x), Word(y)
        if len(x) != len(y):
            raise ValueError(f"width mismatch in {label}")
        if not guard:
            self.folded["vacuous_guard"] += 1
            return
        members = []
        for xk, yk in zip(x, y):
            if not xk and not yk:
                self.folded["trivial_member"] += 1
                continue
            if guard == ONE_F and xk == yk:
                self.folded["trivial_member"] += 1
                continue
            if guard == ONE_F and xk ^ yk == ONE_F:
                raise ValueError(f"constant-false constraint {label}")
            members.append((xk, yk))
        if members:
            self._group(guard, label, members)

    def select(self, name, cases, owner="aux"):
        """One direct word with publicly exclusive case bindings.

        Each case contributes genuine quadratic g*(w+x)=0 packed members.
        The caller must authenticate exclusivity/exhaustivity (here public ROM
        controls); the honest DAG evaluates the XOR of the selected cases.
        No uncommitted nonlinear word is treated as an affine alias.
        """
        cases=[(form(g),Word(x)) for g,x in cases]
        width=len(cases[0][1])
        if not cases or any(len(x)!=width for _,x in cases):raise ValueError("selector widths")
        w=self.word(name,width,"direct",owner)
        for guard,x in cases:
            self.require(guard,w^x,zeros(width),f"select:{name}")
        for bit,column in enumerate(self.segments[name]["ids"]):
            self.selector_defs[column]=[(g,x[bit]) for g,x in cases]
            self.defs.append((column,ZERO,ZERO,ZERO))  # DAG-order marker; explicit cases above
            self.defined.add(column)
        return w

    # ---- base virtual-defined columns (definition layers) --------------------
    def vdefine(self, name, guard, x, offset=None, owner="definition_layer"):
        """A virtual word w with w[k] = guard * x[k] + offset[k]; owned by a definition layer.
        No R1CS row: the owner proves claims on w from the definition."""
        guard, x = form(guard), Word(x)
        offset = zeros(len(x)) if offset is None else Word(offset)
        if len(offset) != len(x):
            raise ValueError("offset width mismatch")
        w = self.word(name, len(x), "virtual", owner)
        for k, column in enumerate(self.segments[name]["ids"]):
            self.defs.append((column, guard, x[k], offset[k]))
            self.defined.add(column)
            self.vdefs[column] = ("prod", guard, x[k], offset[k])
        return w

    def vprod_word(self, name, a, b, owner="definition_layer"):
        """Bitwise product of two words as one virtual word."""
        a, b = Word(a), Word(b)
        w = self.word(name, len(a), "virtual", owner)
        for k, column in enumerate(self.segments[name]["ids"]):
            self.defs.append((column, form(a[k]), form(b[k]), ZERO))
            self.defined.add(column)
            self.vdefs[column] = ("prod", form(a[k]), form(b[k]), ZERO)
        return w

    def vselect(self, name, cases, owner="definition_layer"):
        """A virtual word w = XOR_c guard_c * x_c (publicly exclusive cases), no R1CS rows."""
        cases = [(form(g), Word(x)) for g, x in cases]
        width = len(cases[0][1])
        w = self.word(name, width, "virtual", owner)
        for bit, column in enumerate(self.segments[name]["ids"]):
            self.selector_defs[column] = [(g, x[bit]) for g, x in cases]
            self.defs.append((column, ZERO, ZERO, ZERO))
            self.defined.add(column)
            self.vdefs[column] = ("select", [(g, x[bit]) for g, x in cases])
        return w

    def _group(self, guard, label, members):
        self.groups.setdefault(guard, []).append((label, members))

    def claim(self, owner, role, word, note):
        """Record a non-R1CS reader (Router/Next/boundary) of DIRECT columns."""
        columns = self.segments_ids(word)
        bad = [c for c in columns if self.wires[c]["kind"] != "direct" and c not in self.vdefs]
        if bad:
            raise ValueError(f"{owner}/{role} must read direct columns only")
        self.claims.append(dict(owner=owner, role=role, columns=columns, note=note))

    # ---- emission ----------------------------------------------------------
    def _f128_rows(self):
        rows = []
        for guard, chunks in self.groups.items():
            bins = []
            for label, members in chunks:
                for start in range(0, len(members), PACK):
                    piece = members[start:start + PACK]
                    for b in bins:  # first fit, words are never reordered internally
                        if sum(len(p) for _, p in b) + len(piece) <= PACK:
                            b.append((label, piece))
                            break
                    else:
                        bins.append([(label, piece)])
            for b in bins:
                coeff_b, coeff_c, labels, k = {}, {}, [], 0
                for label, piece in b:
                    labels.append([label, k, len(piece)])
                    for x, y in piece:
                        beta = 1 << k
                        for col in x:
                            coeff_b[col] = coeff_b.get(col, 0) ^ beta
                        for col in y:
                            coeff_c[col] = coeff_c.get(col, 0) ^ beta
                        k += 1
                rows.append(dict(labels=labels, members=k,
                                 A=[[col, 1] for col in sorted(guard)],
                                 B=[[c, v] for c, v in sorted(coeff_b.items()) if v],
                                 C=[[c, v] for c, v in sorted(coeff_c.items()) if v]))
        return rows

    def emit(self):
        f2 = [dict(label=label, A=sorted(a), B=sorted(b), C=sorted(c))
              for a, b, c, label in self.f2]
        f128 = self._f128_rows()
        kinds = Counter(w["kind"] for w in self.wires)
        owners = Counter((w["kind"], w["owner"]) for w in self.wires)
        counts = dict(
            columns=len(self.wires), by_kind=dict(kinds),
            by_owner={f"{k}:{o}": n for (k, o), n in sorted(owners.items())},
            direct_defined=len(self.defined),
            direct_undefined_state=kinds["direct"] - len(self.defined),
            f2_rows=len(f2), f128_rows=len(f128),
            f128_members=sum(r["members"] for r in f128),
            f2_nnz=sum(len(r["A"]) + len(r["B"]) + len(r["C"]) for r in f2),
            f128_nnz=sum(len(r["A"]) + len(r["B"]) + len(r["C"]) for r in f128),
            folded=dict(self.folded))
        return dict(
            name=self.name,
            fields=dict(F2="GF(2)", F128=dict(modulus="X^128+X^7+X^2+X+1",
                                              element_encoding="bit i = coefficient of X^i",
                                              packing_basis="beta_k = X^k = 1<<k, k<128",
                                              guard_coefficients="1")),
            z_layout="z[i] = value of wire i; z[0] = 1; every z[i] is a bit",
            wires=self.wires,
            segments={n: dict(kind=s["kind"], owner=s["owner"], first=s["ids"][0],
                              width=len(s["ids"])) for n, s in self.segments.items()},
            f2=f2, f128=f128, claims=self.claims, counts=counts)

    def liveness(self):
        uses = Counter()
        for a, b, c, _ in self.f2:
            for f in (a, b, c):
                uses.update(f)
        for guard, chunks in self.groups.items():
            n = sum(len(m) for _, m in chunks)
            for col in guard:
                uses[col] += n
            for _, members in chunks:
                for x, y in members:
                    uses.update(x)
                    uses.update(y)
        # the base protocol: a definition layer reads every column of its definition's forms.
        for definition in self.vdefs.values():
            if definition[0] == "prod":
                for f in definition[1:]:
                    uses.update(f)
            else:
                for guard, source in definition[1]:
                    uses.update(guard)
                    uses.update(source)
        claimed = {c for claim in self.claims for c in claim["columns"]}
        dead, unconstrained, unread = [], [], []
        for w in self.wires[1:]:
            i = w["id"]
            if w["kind"] == "direct":
                if i in self.defined and uses[i] < 2 and i not in claimed:
                    dead.append(w["name"])
                if i not in self.defined and uses[i] == 0:
                    unconstrained.append(w["name"])
            elif uses[i] == 0 and i not in claimed:
                unread.append(w["name"])
        return dict(dead_direct=dead, unconstrained_direct=unconstrained,
                    unread_nonconstant=unread, external_claimed_direct=len(claimed))

    # ---- witness -----------------------------------------------------------
    def inputs_from(self, values):
        out = {}
        for name, value in values.items():
            seg = self.segments[name]
            if seg["kind"] == "const":
                raise ValueError("constant column is not an input")
            if not 0 <= value < 1 << len(seg["ids"]):
                raise ValueError(f"value out of range for {name}")
            for k, col in enumerate(seg["ids"]):
                out[col] = (value >> k) & 1
        return out

    def solve(self, inputs):
        z = [None] * len(self.wires)
        z[0] = 1
        for col, value in inputs.items():
            if col == 0 or col in self.defined:
                raise ValueError(f"{self.wires[col]['name']} is defined, not an input")
            if value not in (0, 1):
                raise ValueError("witness columns are bits")
            z[col] = value

        def ev(f):
            v = 0
            for col in f:
                if z[col] is None:
                    raise ValueError(f"missing input {self.wires[col]['name']}")
                v ^= z[col]
            return v

        for column, a, b, offset in self.defs:
            if column in self.selector_defs:
                z[column]=0
                for guard,source in self.selector_defs[column]:
                    z[column]^=ev(guard)&ev(source)
            else:
                z[column] = (ev(a) & ev(b)) ^ ev(offset)
        missing = [self.wires[i]["name"] for i, v in enumerate(z) if v is None]
        if missing:
            raise ValueError(f"missing inputs: {missing[:8]} (+{max(0, len(missing) - 8)})")
        return z

    def value(self, z, name):
        return sum(z[c] << k for k, c in enumerate(self.segments[name]["ids"]))


def check_f2(emitted, z):
    """Failing F2 row indices, evaluated from the sparse rows only."""
    if any(v not in (0, 1) for v in z) or z[0] != 1:
        raise ValueError("z must be a bit vector with z[0]=1")
    bad = []
    for i, row in enumerate(emitted["f2"]):
        a = sum(z[c] for c in row["A"]) & 1
        b = sum(z[c] for c in row["B"]) & 1
        c = sum(z[c] for c in row["C"]) & 1
        if a & b != c:
            bad.append(i)
    return bad


def _sparse(entries, z):
    v = 0
    for col, coeff in entries:
        if z[col]:
            v ^= coeff
    return v


def check_f128(emitted, z):
    """Failing F_2^128 row indices, evaluated from the sparse rows only."""
    if any(v not in (0, 1) for v in z) or z[0] != 1:
        raise ValueError("z must be a bit vector with z[0]=1")
    return [i for i, row in enumerate(emitted["f128"])
            if gf128_mul(_sparse(row["A"], z), _sparse(row["B"], z)) != _sparse(row["C"], z)]
