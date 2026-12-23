"""Exact toy model of ridge-regularized activation steering.

Only the abstract of arXiv:2612.37331 (RidgeSteer) was read.  This lab
does not reproduce the authors' steering matrix, proofs, or benchmarks.
It defines its own vector model, computed exactly with ``Fraction``:

* ``Sigma`` is the benign-reference covariance (symmetric PSD, rational).
* ``v`` is the behaviour direction; steering adds vector ``s``.
* gain            = v . s
* benign distortion = s^T Sigma s   (expected squared perturbation
  energy along benign directions)
* worst-case distortion = ||s||^2   (max of (u.s)^2 over unit u)
* absent energy   = squared norm of the projection of s onto
  null(Sigma), the directions absent from the benign reference.

Methods compared at matched gain (ratios divide by gain^2, so scaling
``s`` does not change them):

* manual:  s = v            (strength alpha only rescales)
* hard:    s = P_null v     (hard null-space projection)
* ridge:   s = (Sigma + lam I)^{-1} v, the unique maximiser of
  v.s - (1/2) s^T Sigma s - (lam/2) ||s||^2 for lam > 0.
"""

from fractions import Fraction
from itertools import product

F = Fraction


def frac(x):
    return x if isinstance(x, Fraction) else Fraction(x)


def diag_matrix(diag):
    d = [frac(x) for x in diag]
    n = len(d)
    return tuple(
        tuple(d[i] if i == j else F(0) for j in range(n)) for i in range(n)
    )


def identity(n):
    return diag_matrix([1] * n)


def mat_add(a, b):
    return tuple(
        tuple(a[i][j] + b[i][j] for j in range(len(a))) for i in range(len(a))
    )


def mat_scale(c, a):
    c = frac(c)
    return tuple(tuple(c * x for x in row) for row in a)


def mat_vec(a, x):
    return tuple(sum(a[i][j] * x[j] for j in range(len(x))) for i in range(len(a)))


def dot(x, y):
    return sum(a * b for a, b in zip(x, y))


def norm2(x):
    return dot(x, x)


def solve(a, b):
    """Exact Gaussian elimination. Raises ValueError if singular."""
    n = len(a)
    rows = [list(a[i]) + [frac(b[i])] for i in range(n)]
    for col in range(n):
        pivot = next((r for r in range(col, n) if rows[r][col] != 0), None)
        if pivot is None:
            raise ValueError("singular matrix")
        rows[col], rows[pivot] = rows[pivot], rows[col]
        pv = rows[col][col]
        rows[col] = [x / pv for x in rows[col]]
        for r in range(n):
            if r != col and rows[r][col] != 0:
                factor = rows[r][col]
                rows[r] = [x - factor * y for x, y in zip(rows[r], rows[col])]
    return tuple(rows[i][n] for i in range(n))


def nullspace_basis(a):
    """Exact basis of {x : a x = 0} via reduced row echelon form."""
    n = len(a)
    rows = [list(row) for row in a]
    pivots = []
    r = 0
    for col in range(n):
        pivot = next((i for i in range(r, n) if rows[i][col] != 0), None)
        if pivot is None:
            continue
        rows[r], rows[pivot] = rows[pivot], rows[r]
        pv = rows[r][col]
        rows[r] = [x / pv for x in rows[r]]
        for i in range(n):
            if i != r and rows[i][col] != 0:
                factor = rows[i][col]
                rows[i] = [x - factor * y for x, y in zip(rows[i], rows[r])]
        pivots.append(col)
        r += 1
        if r == n:
            break
    free = [c for c in range(n) if c not in pivots]
    basis = []
    for f in free:
        vec = [F(0)] * n
        vec[f] = F(1)
        for i, p in enumerate(pivots):
            vec[p] = -rows[i][f]
        basis.append(tuple(vec))
    return basis


def project_onto(basis, x):
    """Orthogonal projection of x onto span(basis), exact."""
    if not basis:
        return tuple(F(0) for _ in x)
    gram = tuple(tuple(dot(bi, bj) for bj in basis) for bi in basis)
    coeffs = solve(gram, tuple(dot(bi, x) for bi in basis))
    return tuple(
        sum(coeffs[k] * basis[k][i] for k in range(len(basis)))
        for i in range(len(x))
    )


def ridge_steer(sigma, v, lam):
    lam = frac(lam)
    if lam <= 0:
        raise ValueError("lam must be positive for a unique maximiser")
    n = len(v)
    return solve(mat_add(sigma, mat_scale(lam, identity(n))), v)


def hard_steer(sigma, v):
    """Projection of v onto null(sigma): zero benign distortion."""
    return project_onto(nullspace_basis(sigma), v)


def manual_steer(v):
    return tuple(frac(x) for x in v)


def objective(sigma, v, s, lam):
    return dot(v, s) - F(1, 2) * dot(s, mat_vec(sigma, s)) - frac(lam) / 2 * norm2(s)


def metrics(sigma, v, s):
    """(gain, benign, worst, absent) as exact Fractions."""
    absent = norm2(project_onto(nullspace_basis(sigma), s))
    return (
        dot(v, s),
        dot(s, mat_vec(sigma, s)),
        norm2(s),
        absent,
    )


def matched_ratios(sigma, v, s):
    """(benign, worst, absent) per unit gain^2; None if gain == 0."""
    gain, benign, worst, absent = metrics(sigma, v, s)
    if gain == 0:
        return None
    return (benign / gain**2, worst / gain**2, absent / gain**2)


def filter_factors(diag, lam):
    """Per-eigendirection gain 1/(sigma_i + lam) for diagonal Sigma."""
    lam = frac(lam)
    return tuple(F(1) / (frac(d) + lam) for d in diag)


def census_directions(values, dim=3):
    """All nonzero vectors with coordinates in ``values``."""
    return [
        tuple(F(x) for x in t)
        for t in product(values, repeat=dim)
        if any(t)
    ]


# Standard instance used across the benchmark.
SIGMA = diag_matrix([4, 1, 0])
V = (F(1), F(1), F(1))
LAMBDAS = [F(1, 16), F(1, 8), F(1, 4), F(1, 2), F(1), F(2), F(4), F(8), F(16)]
