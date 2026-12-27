"""Independent, read-only checks for the ranked review and pilot examples.

Run with Python 3.12 or later from any directory. No input files are needed.
The small grid counts one case per design and ternary history. For n=2..5
it includes every 1<=a<n, 1<=m<=n-a, 0<=L<a, 1<=u<=a-L, 0<=q<=n-a,
and each of the 3**n strings of marks. Every a-subset is visited in each
case. The total is sum(3**n * (n-a)*(n-a+1)*a*(a+1)//2 for n,a) = 30,960.

The larger examples check attainable points and analytic bounds. They do
not require a dynamic-programming search or establish global optimality
of the supporting line through two witnesses.
"""
from fractions import Fraction as F
from itertools import combinations, product
from math import comb


def choose(n, k):
    return comb(n, k) if 0 <= k <= n else 0


def direct_count(n, a, q, L, u):
    """Simultaneous Direct bound, in units of one review mask."""
    Q = min(q, (n - a - 1) // 2)
    good = sum(
        choose(x + L, L)
        * choose(x + y, y)
        * choose(n - L - 2 - 2*x - y, a - L - 1 - y)
        for x in range(Q + 1)
        for y in range(u)
    )
    return comb(n, a) - good


def enumerate_reviews(z, a, m, q, L, u):
    """Scan every prefix of each possible review without using a stop rule."""
    releases = errors = gain = any_error = 0
    for sample in combinations(range(len(z)), a):
        g = h = G = H = unrevised = 0
        last = None
        failed = False
        for j, mark in enumerate(z):
            if j in sample:
                g += mark == 1
                h += mark == -1
            else:
                G += mark == 1
                H += mark == -1
                unrevised += 1
            if h <= L and g >= u and unrevised >= m:
                last = (G, H)
                failed |= G <= H or H > q
        any_error += failed
        if last is not None:
            G, H = last
            releases += 1
            errors += G <= H or H > q
            gain += G - H
    return (releases, errors, gain), any_error


def count_stops(z, a, m, q, L, u):
    """Count releases, unsafe releases and total net gain by stopping position."""
    n = len(z)
    p = b = c = releases = errors = gain = 0
    for j, mark in enumerate(z):
        if mark == -1:
            # Position j+1 is the (L+1)st reviewed harm.
            for g in range(u, min(p, a - 1 - L) + 1):
                top = min(c, a - 1 - L - g, j - L - g - m)
                G, H = p - g, b - L
                for ell in range(top + 1):
                    ways = (choose(b, L) * choose(p, g) * choose(c, ell)
                            * choose(n - j - 1, a - 1 - L - g - ell))
                    releases += ways
                    errors += ways * (G <= H or H > q)
                    gain += ways * (G - H)
        p += mark == 1
        b += mark == -1
        c += mark == 0
    # A terminal pass always retains n-a positions, at least m on this grid.
    assert n - a >= m
    for h in range(min(b, L) + 1):
        for g in range(u, min(p, a - h) + 1):
            G, H = p - g, b - h
            ways = choose(b, h) * choose(p, g) * choose(c, a - h - g)
            releases += ways
            errors += ways * (G <= H or H > q)
            gain += ways * (G - H)
    return releases, errors, gain


def small_grid():
    cases = masks = 0
    for n in range(2, 6):
        for a in range(1, n):
            for L in range(a):
                for u in range(1, a - L + 1):
                    for q in range(n - a + 1):
                        upper = direct_count(n, a, q, L, u)
                        for m in range(1, n - a + 1):
                            for z in product((-1, 0, 1), repeat=n):
                                args = (z, a, m, q, L, u)
                                result, any_error = enumerate_reviews(*args)
                                assert result == count_stops(*args), args
                                assert result[1] <= any_error <= upper, args
                                cases += 1
                                masks += comb(n, a)
    assert cases == 30960
    print(f"Small grid: {cases:,} design-history pairs, {masks:,} masks")


def gates_and_witnesses():
    n, a, m, q = 130, 53, 20, 15
    rho, gamma, delta = F(1, 2), F(1, 20), F(1, 20)
    D = comb(n, a)
    bounds = {(L, u): F(direct_count(n, a, q, L, u), D)
              for L in range(a) for u in range(1, a - L + 1)}
    eligible = sum(B <= gamma for B in bounds.values())
    assert (len(bounds), eligible) == (1431, 204)
    print(f"Menu: {eligible} eligible gates out of {len(bounds):,}")

    z1 = (1,)*14 + (0,)*44 + (-1,)*4 + (1, -1)*15 + (1,)*38
    z2 = (1,)*91 + (0,)*20 + (-1,)*19
    assert len(z1) == len(z2) == n
    r1, e1, _ = (F(x, D) for x in count_stops(z1, a, m, q, 3, 14))
    r2, e2, _ = (F(x, D) for x in count_stops(z2, a, m, q, 3, 14))
    assert 0 < r1 == e1 < rho and r2 == 1
    assert e1 == F(373511321055088050473205344239140128, D)
    assert e2 == F(137185436604564613127579032600558560, D)
    pi = (r2 - rho) / (r2 - r1)
    assert pi*r1 + (1-pi)*r2 == rho
    conditional = (pi*e1 + (1-pi)*e2) / rho
    assert F("0.0498561464101") < conditional < F("0.0498561464102")
    print(f"Two witnesses: ({float(r1):.15f}, {float(e1):.15f}), "
          f"({float(r2):.15f}, {float(e2):.15f})")
    print(f"Mixture conditional risk: {float(conditional):.15f}")

    # C_w(gamma) is the supremum over all fixed histories for gate (3,14).
    # The first witness yields the lower bound. Since E_z<=R_z and E_z<=B,
    # E_z-gamma*R_z <= (1-gamma)*B for every history.
    lower, upper = e1 - gamma*r1, (1-gamma)*bounds[3, 14]
    assert 0 <= upper - lower < F("1.64e-13")
    assert delta * upper < F("0.001703")
    print("C_w(.05) lower and upper bounds (exact fractions):", lower, upper)
    print(f"Bound gap: {float(upper-lower):.12g}")
    print(f"Upper bound on delta*C_w(.05): {float(delta*upper):.16f}")


def other_examples():
    r = F(comb(22, 13), comb(26, 13))
    w = F(115, 219)
    assert r == F(11, 230) and w*r + (1-w) == F(1, 2)
    assert w*r / F(1, 2) == F(11, 219) > F(1, 20)
    binomial = F(sum(comb(30, j) for j in range(20, 31)), 2**30)
    finite = F(sum(comb(35, j)*comb(25, 30-j) for j in range(20, 31)),
               comb(60, 30))
    assert F(".04936") < binomial < F(".04937")
    assert F(".14745") < finite < F(".14746")
    print(f"Binomial and finite tails: {float(binomial):.10f}, {float(finite):.10f}")
    # Each pair (N,k) uses the proposed count s. Test the preceding count
    # with binary lists, then replace each certain release by a nearly
    # certain release to give a strict violation of the 1/2 release floor.
    designs = [(60, 10, 9), (60, 20, 16), (60, 30, 23), (60, 40, 31),
               (60, 50, 41), (12, 8, 9), (20, 10, 10), (40, 20, 16),
               (80, 40, 29), (100, 50, 35)]
    near = 1 - F(comb(90, 13), comb(130, 53))
    for n, k, s in designs:
        b = (n-k)//2
        count = s-1+b
        tail = F(sum(choose(count, j)*choose(n-count, k-j)
                     for j in range(s-1, k+1)), comb(n, k))
        assert F(1, 20) < tail * near**k < tail
    print("All ten preceding-count counterexamples exceed .05.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions by running without -O.")
    small_grid()
    gates_and_witnesses()
    other_examples()
