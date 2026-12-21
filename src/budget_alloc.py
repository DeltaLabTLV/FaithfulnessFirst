"""Map a query budget Q to explainer hyperparameters (paper cost equations).

Q = recommender evaluations per explained instance (u, y), summed over the
ke grid (K = 5); one forward = 1, one forward+backward = 2. Allocation picks
the hyperparameter values whose PAPER-equation cost is <= Q. Grid: Q in
{50, 100}. The paper's equations are the ground truth:

    lime     Q = S                              -> num_samples   = Q
    lire     Q = S + 1, Q >= 10                  -> num_of_perturbations = Q - 1
                                                   (the "+1" is the anchor
                                                   all-kept row lire.py always
                                                   prepends; realized cost =
                                                   max(Q-1, min_perturbations)+1,
                                                   min_perturbations=10 by
                                                   default -- independent of H
                                                   since lire.py's
                                                   bounded_budget=True default;
                                                   was ceiling-in-H pre-fix,
                                                   see lire.py history. Q=10 is
                                                   accepted despite Q-1=9 <
                                                   min_perturbations=10 --
                                                   realized cost is a known,
                                                   fixed 11 (one over), same
                                                   policy configs/budget/
                                                   q10.yaml already commits to)
    shap     Q = 2*N_b                          -> num_baselines = Q // 2
                                                   (one attribution pass per
                                                   background, fwd+bwd = 2 evals.
                                                   captum additionally forwards a
                                                   duplicated input row per
                                                   background, which this
                                                   equation deliberately does NOT
                                                   charge -- the same convention
                                                   as ig, whose baseline is path
                                                   point 0 counted once. NOTE the
                                                   real captum row count is
                                                   4*N_b, so at equal nominal Q
                                                   shap forwards ~2x the rows of
                                                   the other explainers)
    ig       Q = 2*(P+1)                        -> num_steps     = Q // 2 - 1
                                                   (spinrec, method=zeros)
    spinrec  Q = (N_b+1)*2*(P+1) + K*(N_b+2)    -> admitted (N_b, P) pairs,
                                                   N_b >= 1. Either sweep the
                                                   split (--emit splits / --n-b)
                                                   or pin P and take the largest
                                                   feasible N_b (--fix-p), which
                                                   makes the allocation a single
                                                   deterministic entry per Q.
                                                   N_b+1 IG passes (sampled +
                                                   zero); the mean candidate is
                                                   the average of the sampled
                                                   maps (query-free)
    lxr_itf  Q = 4*tau + K*(tau+1)              -> n_steps = (Q - K) // (4 + K)
    pls      Q = sum_ke B_ev(ke)                -> per-ke eval_budget;
                                                   num_restarts = 5 (fixed)
    random / pop / reverse / lxr : Q = 0        -> no knob; run once, no overrides

Usage (prints Hydra overrides on stdout; non-zero exit on any invalid ask):
    python src/budget_alloc.py lime 50
    python src/budget_alloc.py spinrec 50 --emit splits    # admitted (N_b, P)
    python src/budget_alloc.py spinrec 50 --n-b 2          # one split's overrides
    python src/budget_alloc.py spinrec 50 --fix-p 3        # pin P, max feasible N_b
    python src/budget_alloc.py pls 50 --scheme uniform
    python src/budget_alloc.py pls 50 --scheme linear --ke 3
"""

from __future__ import annotations

import argparse
import sys

K = 5
FREE = ("random", "pop", "reverse", "lxr")  # Q = 0, budget-invariant
PLS_SCHEMES = ("uniform", "linear", "inverse")
PLS_RESTARTS = 5  # fixed (user decision); pls spends restarts*ceil(B/restarts),
                  # so every per-ke budget must be a multiple of 5.


def spinrec_splits(q: int) -> list[tuple[int, int, int]]:
    """All (N_b, P, cost) with paper cost <= q, P >= 1 and N_b >= 1, ascending N_b.

    N_b >= 1 because the mean candidate is the average of the N_b sampled
    candidates' attribution maps — undefined when nothing was sampled.
    """
    out = []
    n_b = 1
    while True:
        p = (q - K * (n_b + 2)) // (2 * (n_b + 1)) - 1
        if p < 1:
            break
        out.append((n_b, p, (n_b + 1) * 2 * (p + 1) + K * (n_b + 2)))
        n_b += 1
    return out


def spinrec_fixed_p(q: int, p: int) -> int:
    """Largest N_b whose paper cost is <= q with P pinned to ``p`` (0 if none).

    Inverts Q = (N_b+1)*2*(P+1) + K*(N_b+2) for N_b:
        N_b = (q - 2*(p+1) - 2*K) // (2*(p+1) + K)
    Pinning P collapses the tuned split axis to ONE deterministic entry per Q
    (at p=3, K=5 the cost is 13*N_b + 18 -> N_b = 2/6/75 at Q = 50/100/1000),
    instead of the 4/9/109 admitted splits ``spinrec_splits`` enumerates.
    """
    return (q - 2 * (p + 1) - 2 * K) // (2 * (p + 1) + K)


def pls_bins(q: int, scheme: str) -> list[int]:
    """Per-ke eval_budget under `scheme`, each a multiple of 5, summing to q.

    Largest-remainder rounding in units of 5, floor of one unit per ke;
    indices bumped up by the floor get lowest priority for remainders.
    """
    if q % PLS_RESTARTS:
        sys.exit(f"budget_alloc: Q={q} must be a multiple of {PLS_RESTARTS} for pls")
    units = q // PLS_RESTARTS
    w = {"uniform": [1.0] * 5, "linear": [1.0, 2, 3, 4, 5],
         "inverse": [1.0, 1 / 2, 1 / 3, 1 / 4, 1 / 5]}[scheme]
    ideal = [units * wi / sum(w) for wi in w]
    base = [int(x) for x in ideal]
    bumped = [i for i in range(5) if base[i] == 0]
    base = [max(1, b) for b in base]
    order = sorted((i for i in range(5) if i not in bumped),
                   key=lambda i: ideal[i] - int(ideal[i]), reverse=True) + bumped
    j = 0
    while sum(base) < units:
        base[order[j % 5]] += 1
        j += 1
    while sum(base) > units:  # floor-of-one bumps can overshoot on tiny q
        base[base.index(max(base))] -= 1
    return [PLS_RESTARTS * b for b in base]


def overrides(explainer: str, q: int, n_b: int | None,
              scheme: str | None, ke: int | None,
              entry: str | None = None,
              fix_p: int | None = None) -> list[str]:
    """Hydra overrides for one (explainer, Q) cell. SystemExit on invalid ask.

    ``entry`` is the all_explainers key the overrides are emitted under
    (default: the explainer name). Distinct keys let several configs of the
    same explainer run queued in ONE eval process (model loaded once).
    """
    entry = entry or explainer
    def p(key: str, val) -> str:
        return f"++all_explainers.{entry}.params.{key}={val}"
    # ++ on a params sub-key drops the group's `name:` -> always restate it.
    # `ig` is its own registered explainer (IGExplainer, spinrec's IG core
    # pinned to the zero baseline) -- it used to alias to name=spinrec before
    # that class existed, which collided its results with spinrec's under one
    # label whenever both ran in the same job.
    name = [f"++all_explainers.{entry}.name={explainer}"]

    if explainer in FREE:
        sys.exit(f"budget_alloc: {explainer} is budget-invariant (Q=0); "
                 "run it once without overrides")
    if explainer == "lime":
        return name + [p("num_samples", q)]
    if explainer == "lire":
        # lire.py's realized forward count is max(num_of_perturbations,
        # min_perturbations) + 1 (bounded_budget=True, the default) --
        # independent of H, so num_of_perturbations = q - 1 lands the
        # realized cost exactly on q. The "- 1" accounts for the anchor
        # (all-kept) row lire.py always prepends. 10 below must match
        # lire.py's min_perturbations default (10). At q=10, q-1=9 < 10, so
        # the min_perturbations floor still wins and realized cost is a
        # known, fixed 11 (one over) -- accepted deliberately, same policy
        # configs/budget/q10.yaml already commits to. Below q=10 the
        # relative overspend grows without an accepted precedent, so that's
        # still rejected.
        if q < 10:
            sys.exit("budget_alloc: lire needs Q >= 10 (below that, "
                      "lire.py's min_perturbations=10 floor makes "
                      "num_of_perturbations a no-op regardless of Q)")
        return name + [p("num_of_perturbations", q - 1)]
    if explainer == "shap":
        if q < 4:
            sys.exit("budget_alloc: shap needs Q >= 4 (captum: num_baselines >= 2)")
        return name + [p("num_baselines", q // 2)]
    if explainer == "ig":
        num_steps = q // 2 - 1
        if num_steps < 1:
            sys.exit("budget_alloc: ig needs Q >= 4 (num_steps = Q//2 - 1 >= 1)")
        return name + [p("method", "zeros"), p("num_steps", num_steps)]
    if explainer == "spinrec":
        if fix_p is not None:  # pinned P -> one deterministic entry, no tuning
            nb = spinrec_fixed_p(q, fix_p)
            if nb < 1:
                sys.exit(f"budget_alloc: spinrec infeasible at Q={q} with P={fix_p} "
                         f"(needs Q >= {2 * (fix_p + 1) + 2 * K + 2 * (fix_p + 1) + K})")
            return name + [p("num_baseline_samples", nb), p("num_steps", fix_p)]
        splits = {nb: pp for nb, pp, _ in spinrec_splits(q)}
        if n_b is None or n_b not in splits:
            sys.exit(f"budget_alloc: spinrec needs --n-b in {sorted(splits)} at Q={q}")
        return name + [p("num_baseline_samples", n_b), p("num_steps", splits[n_b])]
    if explainer == "lxr_itf":
        tau = (q - K) // (4 + K)
        if tau < 1:
            sys.exit(f"budget_alloc: lxr_itf infeasible at Q={q} (needs Q >= {4 + 2 * K})")
        return name + [p("n_steps", tau)]
    if explainer == "pls":
        if scheme not in PLS_SCHEMES:
            sys.exit(f"budget_alloc: pls needs --scheme in {PLS_SCHEMES}")
        bins = pls_bins(q, scheme)
        base = name + [p("num_restarts", PLS_RESTARTS)]
        if scheme == "uniform":  # one scalar, one run, monotonic stays valid
            return base + [p("eval_budget", bins[0])]
        if ke is None or not 1 <= ke <= K:  # one run per ke; compare on _raw keys
            sys.exit(f"budget_alloc: pls --scheme {scheme} needs --ke in 1..{K}")
        return base + [p("eval_budget", bins[ke - 1]), f"fidelity.ke_grid=[{ke}]"]
    sys.exit(f"budget_alloc: unknown explainer {explainer!r}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("explainer")
    ap.add_argument("budget", type=int)
    ap.add_argument("--n-b", type=int, default=None, help="spinrec: which split")
    ap.add_argument("--fix-p", type=int, default=None,
                    help="spinrec: pin num_steps=P and take the largest feasible N_b")
    ap.add_argument("--scheme", default=None, help=f"pls: {PLS_SCHEMES}")
    ap.add_argument("--ke", type=int, default=None, help="pls non-uniform: which ke")
    ap.add_argument("--entry", default=None,
                    help="all_explainers entry key (default: explainer name)")
    ap.add_argument("--emit", default="hydra", choices=("hydra", "splits", "bins"))
    a = ap.parse_args()

    if a.emit == "splits":
        for n_b, p_, cost in spinrec_splits(a.budget):
            print(n_b, p_, cost)
        return
    if a.emit == "bins":
        for s in PLS_SCHEMES:
            print(s, *pls_bins(a.budget, s))
        return
    print(" ".join(overrides(a.explainer, a.budget, a.n_b, a.scheme, a.ke,
                             a.entry, a.fix_p)))


if __name__ == "__main__":
    main()
