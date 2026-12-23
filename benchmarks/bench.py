"""Eight exact tables for ridgesteer-lab. Run: python3 -m benchmarks.bench"""

from collections import Counter
from fractions import Fraction as F
from itertools import permutations, product

from ridgesteer.core import (
    LAMBDAS,
    SIGMA,
    V,
    census_directions,
    diag_matrix,
    filter_factors,
    hard_steer,
    manual_steer,
    matched_ratios,
    metrics,
    objective,
    ridge_steer,
)


def pct(x):
    return f"{float(x) * 100:.2f}%"


def r4(x):
    return f"{float(x):.4f}"


def table1():
    print("== 1. Lambda sweep, Sigma=diag(4,1,0), v=(1,1,1) ==")
    print("lam      s                       gain    benign  worst   absent  ratios(ben,worst,abs)")
    for lam in LAMBDAS:
        s = ridge_steer(SIGMA, V, lam)
        m = metrics(SIGMA, V, s)
        r = matched_ratios(SIGMA, V, s)
        print(
            f"{str(lam):8} {str(tuple(str(x) for x in s)):26}"
            f"{r4(m[0]):8}{r4(m[1]):8}{r4(m[2]):8}{r4(m[3]):8}"
            f"  ({r4(r[0])}, {r4(r[1])}, {r4(r[2])})"
        )
    print("filter factors 1/(sigma+lam), lam=1/2:",
          [str(x) for x in filter_factors([4, 1, 0], F(1, 2))])
    print("objective at optimum = gain/2 exactly:",
          all(objective(SIGMA, V, ridge_steer(SIGMA, V, lam), lam)
              == metrics(SIGMA, V, ridge_steer(SIGMA, V, lam))[0] / 2
              for lam in LAMBDAS))


def table2():
    print("\n== 2. Matched-gain comparison (ratios per gain^2) ==")
    for name, s in [("manual s=v", manual_steer(V)),
                    ("hard P_null v", hard_steer(SIGMA, V))]:
        m = metrics(SIGMA, V, s)
        r = matched_ratios(SIGMA, V, s)
        print(f"{name:16} gain={r4(m[0])} ratios=({r4(r[0])}, {r4(r[1])}, {r4(r[2])})")
    for lam in [F(1, 16), F(1, 2), F(2), F(16), F(256)]:
        r = matched_ratios(SIGMA, V, ridge_steer(SIGMA, V, lam))
        print(f"ridge lam={str(lam):6} ratios=({r4(r[0])}, {r4(r[1])}, {r4(r[2])})")


def table3():
    print("\n== 3. Census of behaviour directions v in {-2..2}^3 \\ {0} ==")
    vs = census_directions(range(-2, 3))
    print(f"{len(vs)} directions, Sigma=diag(4,1,0)")
    for lam in [F(1, 8), F(1, 2), F(2)]:
        ben_win = worst_win = ben_eq = hard_zero = 0
        hard_worst_win = hard_n = 0
        for v in vs:
            rr = matched_ratios(SIGMA, v, ridge_steer(SIGMA, v, lam))
            rm = matched_ratios(SIGMA, v, manual_steer(v))
            ben_win += rr[0] < rm[0]
            ben_eq += rr[0] == rm[0]
            worst_win += rr[1] < rm[1]
            rh = matched_ratios(SIGMA, v, hard_steer(SIGMA, v))
            if rh is None:
                hard_zero += 1
            else:
                hard_n += 1
                hard_worst_win += rr[1] < rh[1]
        print(f"lam={lam}: ridge benign<manual {ben_win}/{len(vs)} "
              f"(equal {ben_eq}), worst<manual {worst_win}/{len(vs)}, "
              f"hard gain=0 {hard_zero}/{len(vs)}, "
              f"ridge worst<hard {hard_worst_win}/{hard_n}")


def table4():
    print("\n== 4. Absent component t: v=(1,1,t), lam=1/2 ==")
    for t in [F(0), F(1, 4), F(1, 2), F(1), F(2), F(4)]:
        v = (F(1), F(1), t)
        out = []
        for name, s in [("ridge", ridge_steer(SIGMA, v, F(1, 2))),
                        ("manual", manual_steer(v)),
                        ("hard", hard_steer(SIGMA, v))]:
            r = matched_ratios(SIGMA, v, s)
            out.append(f"{name}=" + ("gain0" if r is None
                                     else f"({r4(r[0])},{r4(r[1])})"))
        print(f"t={str(t):4} " + "  ".join(out))


def table5():
    print("\n== 5. Spectrum census diag(a,b,0), v=(1,1,1), lam=1/2; rank-k hard ==")
    for a in [F(1, 4), F(1), F(4), F(16)]:
        row = []
        for b in [F(1, 4), F(1), F(4), F(16)]:
            r = matched_ratios(diag_matrix([a, b, 0]), V,
                               ridge_steer(diag_matrix([a, b, 0]), V, F(1, 2)))
            row.append(f"b={b}:({r4(r[0])},{r4(r[1])})")
        print(f"a={str(a):5} " + "  ".join(row))
    for k in range(4):
        s = tuple(V[i] if i >= k else F(0) for i in range(3))
        r = matched_ratios(SIGMA, V, s)
        print(f"hard rank-{k} truncation: s={tuple(str(x) for x in s)} "
              + ("gain=0" if r is None else f"ratios=({r4(r[0])}, {r4(r[1])}, {r4(r[2])})"))


def table6():
    print("\n== 6. Misestimated Sigma (permutations of diag(4,1,0)), true Sigma fixed ==")
    for hat in sorted(set(permutations([F(4), F(1), F(0)]))):
        sh = diag_matrix(hat)
        rr = matched_ratios(SIGMA, V, ridge_steer(sh, V, F(1, 2)))
        rh = matched_ratios(SIGMA, V, hard_steer(sh, V))
        print(f"hat={tuple(str(x) for x in hat)} ridge=({r4(rr[0])}, {r4(rr[1])}) "
              f"hard=({r4(rh[0])}, {r4(rh[1])})")
    print("absent direction secretly has benign mass eps (estimator assumes 0):")
    for eps in [F(0), F(1, 16), F(1, 4), F(1), F(4)]:
        st = diag_matrix([4, 1, eps])
        re_ = matched_ratios(st, V, ridge_steer(SIGMA, V, F(1, 2)))
        rh = matched_ratios(st, V, hard_steer(SIGMA, V))
        rt = matched_ratios(st, V, ridge_steer(st, V, F(1, 2)))
        print(f"eps={str(eps):5} ridge-est=({r4(re_[0])}, {r4(re_[1])}) "
              f"hard-est=({r4(rh[0])}, {r4(rh[1])}) ridge-true=({r4(rt[0])}, {r4(rt[1])})")


def table7():
    print("\n== 7. Finite benign examples: each example is e1 w.p. 4/5, e2 w.p. 1/5 ==")
    print("estimator sees only the span of sampled directions; v=(1,1,1), lam=1/2")
    states = [
        # (prob exponent base, estimated Sigma diag)
        (F(4, 5), [4, 0, 0], "only e1 seen"),
        (F(1, 5), [0, 1, 0], "only e2 seen"),
    ]
    for n in range(1, 9):
        probs = [(p**n, diag) for p, diag, _ in states]
        probs.append((1 - sum(p for p, _ in probs), [4, 1, 0]))
        line = f"n={n}: P(only e1)={pct(probs[0][0])} P(both)={pct(probs[2][0])}"
        for name, fn in [("hard", lambda sh: hard_steer(sh, V)),
                         ("ridge", lambda sh: ridge_steer(sh, V, F(1, 2)))]:
            eb = sum(p * matched_ratios(SIGMA, V, fn(diag_matrix(d)))[0]
                     for p, d in probs)
            ew = sum(p * matched_ratios(SIGMA, V, fn(diag_matrix(d)))[1]
                     for p, d in probs)
            line += f"  {name} E[ben]={r4(eb)} E[worst]={r4(ew)}"
        print(line)


def table8():
    print("\n== 8. Noisy behaviour estimate v_hat = v + delta, delta in {-1/2,0,1/2}^3 ==")
    deltas = list(product([F(-1, 2), F(0), F(1, 2)], repeat=3))
    for lam in [F(1, 8), F(1, 2), F(2), F(8)]:
        ms = [metrics(SIGMA, V, ridge_steer(SIGMA, tuple(V[i] + d[i] for i in range(3)), lam))
              for d in deltas]
        mean = [sum(m[i] for m in ms) / len(ms) for i in range(3)]
        print(f"lam={str(lam):4} mean gain={r4(mean[0])} min gain={r4(min(m[0] for m in ms))} "
              f"mean benign={r4(mean[1])} mean worst={r4(mean[2])}")
    print("lambda selection on validation v_val=v+delta, utility gain-mu*(benign+worst):")
    lams = LAMBDAS[:-1]
    for mu in [F(1, 4), F(1, 2), F(1), F(2)]:
        def util(vv, s):
            m = metrics(SIGMA, vv, s)
            return m[0] - mu * (m[1] + m[2])
        oracle = max(lams, key=lambda lam: util(V, ridge_steer(SIGMA, V, lam)))
        sel, regrets = Counter(), []
        for d in deltas:
            vv = tuple(V[i] + d[i] for i in range(3))
            chosen = max(lams, key=lambda lam: util(vv, ridge_steer(SIGMA, vv, lam)))
            sel[chosen] += 1
            regrets.append(util(V, ridge_steer(SIGMA, V, oracle))
                           - util(V, ridge_steer(SIGMA, V, chosen)))
        print(f"mu={mu}: oracle lam={oracle} selected={dict(sorted(sel.items()))} "
              f"mean regret={r4(sum(regrets) / len(regrets))} max={r4(max(regrets))}")


if __name__ == "__main__":
    for fn in [table1, table2, table3, table4, table5, table6, table7, table8]:
        fn()
