"""Exhaustive audit permutations and upper point sets, no model or DP imports.

Each position may be a gain +1, a harm -1, or a tie 0. For each fixed
sequence and reviewed subset, literally visit all nonempty prefixes in order.
Overwrite the error flag on each passing prefix and count the final flags.
Integer bit fields only batch the comparisons across different gate settings.
"""
from fractions import Fraction
from itertools import combinations, product
from math import comb
from pathlib import Path
import json

OUT = Path(__file__).resolve().parent
SIGNS = (-1, 0, 1)


def brutepoint(z, a, L, u, q, m):
    """Independent scalar definition, including impossible gates."""
    r = e = 0
    for audited in combinations(range(len(z)), a):
        for j in range(len(z), 0, -1):
            g = sum(z[i] == 1 for i in audited if i < j)
            h = sum(z[i] == -1 for i in audited if i < j)
            keep = [z[i] for i in range(j) if i not in audited]
            if g >= u and h <= L and len(keep) >= m:
                r += 1
                e += int(sum(keep) <= 0 or keep.count(-1) > q)
                break
    return r, e


def layouts(A, a):
    n = A - a
    return [(L, u, q, m) for L in range(a) for u in range(1, a-L+1)
            for q in range(n+1) for m in range(n+1)]


def grid(A, a):
    """Keep a worst witness for each attainable release count and gate."""
    settings = layouts(A, a)
    n = A - a
    den = comb(A, a)
    stride = den.bit_length()
    mask = (1 << stride) - 1
    # Assign each setting a separate integer counter with room for den hits.
    bits = [1 << (stride * i) for i in range(len(settings))]
    pass_masks = {(g, h, t): sum(v for v, (L, u, _, m) in zip(bits, settings)
                                 if g >= u and h <= L and t >= m)
                  for g in range(a+1) for h in range(a+1-g) for t in range(n+1)}
    unsafe = [sum(v for v, (_, _, q, _) in zip(bits, settings) if q < k)
              for k in range(n+2)]
    audits = [tuple(i in J for i in range(A)) for J in combinations(range(A), a)]
    best = [{} for _ in settings]
    for z in product(SIGNS, repeat=A):
        R = E = 0
        for audited in audits:
            release = error = g = h = t = net = harms = 0
            for x, reviewed in zip(z, audited):
                if reviewed:
                    g += x == 1
                    h += x == -1
                else:
                    t += 1
                    net += x
                    harms += x == -1
                passing = pass_masks[g, h, t]
                if passing:
                    release |= passing
                    # A later pass can erase an earlier error, or introduce one.
                    failed = unsafe[n+1 if net <= 0 else harms]
                    error = (error & ~passing) | (passing & failed)
            R += release
            E += error
        for record in best:
            r, e = R & mask, E & mask
            R >>= stride
            E >>= stride
            assert 0 <= e <= r <= den
            if r not in record or record[r][0] < e:
                record[r] = e, z
        assert R == E == 0
    for (L, u, q, m), record in zip(settings, best):
        assert record[0][0] == 0 and den in record
        points = [[r, record[r][0]] for r in sorted(record)]
        # Check every retained witness by direct scalar enumeration from the right.
        for r, e in points:
            assert brutepoint(record[r][1], a, L, u, q, m) == (r, e)
        yield dict(A=A, a=a, L=L, u=u, q=q, m=m, den=den, points=points), record


def upper(points):
    """Maximal concave polygonal frontier. Slopes decrease strictly."""
    hull = []
    for r, e in points:
        while len(hull) >= 2:
            x, y = hull[-2]
            z, w = hull[-1]
            if (w-y)*(r-z) > (e-w)*(z-x):
                break
            hull.pop()
        hull.append([r, e])
    for (x, y), (z, w) in zip(hull, hull[1:]):
        assert all((r-x)*(w-y) >= (e-y)*(z-x) for r, e in points)
    return hull


def extrema(points, p, d):
    """Numerators for max(dE - pR) and max R. Divide both by C(A,a)."""
    assert d > 0
    return max(d*e-p*r for r,e in points), max(r for r,e in points)


def all_gains(A, a, q, m):
    """Closed form for the gate demanding every reviewed candidate be a gain."""
    n = A - a
    assert 0 < a < A and 0 <= m <= n and q >= 0
    limit = a + max(n//2, n-q-1)
    points = [[0,0]] + [[comb(p,a),comb(p,a) if p <= limit else 0] for p in range(a,A+1)]
    return dict(A=A,a=a,L=0,u=a,q=q,m=m,den=comb(A,a),points=points)


def calibrated_example():
    row = all_gains(26,13,3,13)
    d = row['den']
    hull = upper(row['points'])
    b = Fraction(hull[1][0],d)
    assert b == Fraction(11,230) < Fraction(1,20)
    assert hull == [[0,0],[497420,497420],[d,0]]
    assert [d//2,0] in row['points']
    assert max(e for r,e in row['points'] if 2*r>=d) == 0
    mass = Fraction(1,2)/(1-b)
    assert mass*b+(1-mass) == Fraction(1,2)
    assert 2*mass*b == Fraction(11,219) > Fraction(1,20)
    write('calibrated.json', dict(**row, upper=hull, release_floor='1/2',
                                  boundary_history_mass=str(mass),
                                  fixed='0', mixed=str(2*mass*b)))


def conditional_gap(row, record, hull):
    """Seek a strict gap at an ATTAINABLE floor. Retain exact fractions."""
    if row['m'] < 1 or row['q'] < 1:
        return None
    for i, (r, e) in enumerate(row['points']):
        if 2*r < row['den'] or r == row['den']:
            continue
        fixed, who = max((Fraction(k, t), t) for t, k in row['points'][i:])
        for (x, y), (z, w) in zip(hull, hull[1:]):
            if x < r < z:
                mix = Fraction((z-r)*y + (r-x)*w, (z-x)*r)
                if 0 < fixed < mix < 1:
                    return dict(design={k:v for k,v in row.items() if k!='points'},
                                r_floor=r, fixed=str(fixed), mixed=str(mix),
                                fixed_winner=record[who][1],
                                endpoints=[dict(R=t, E=record[t][0], marks=record[t][1])
                                           for t in (x,z)],
                                weight_left=str(Fraction(z-r,z-x)), points=row['points'],
                                upper=hull)
    return None


def write(name, obj):
    s = json.dumps(obj, separators=(',', ':'), allow_nan=False)
    if isinstance(obj, list):
        s = '[\n' + ',\n'.join(json.dumps(t, separators=(',',':')) for t in obj) + '\n]'
    (OUT/name).write_text(s+'\n', encoding='utf-8', newline='\n')


def main():
    if not __debug__:
        raise RuntimeError('Run with assertions enabled')
    for z in product(SIGNS, repeat=5):
        assert brutepoint(z, 2, 0, 3, 0, 0) == (0,0)
        assert brutepoint(z, 2, 0, 1, 0, 4) == (0,0)
    slopes = [(0,1),(1,20),(1,5),(1,2),(1,1),(-1,1)]
    results = []
    extra = []
    example = None
    for A in range(2,9):
        for a in range(1,A):
            for row, record in grid(A,a):
                if row['u'] == a:
                    assert row == all_gains(A,a,row['q'],row['m'])
                results.append(row)
                hull = upper(row['points'])
                support = []
                for p,d in slopes:
                    v,r = extrema(row['points'],p,d)
                    assert (v,r) == extrema(hull,p,d)
                    support.append([p,d,v])
                extra.append(dict(index=len(results)-1, upper=hull, max_R=r, support=support))
                if not example:
                    example = conditional_gap(row,record,hull)
        print('A', A, 'designs so far', len(results),flush=True)
    assert example
    write('brute.json',results)
    write('upper.json',extra)
    write('counterexample.json',example)
    calibrated_example()
    print('Grid with max E attainable at R=E:',
          sum(max(e for r,e in t['points']) == max(r for r,e in t['points'] if r==e)
              for t in results))
    print('Hulls including a negative slope:',
          sum(t['upper'][-1][1] < t['upper'][-2][1] for t in extra))
    print('Equivalent scalar evaluations:',
          sum(3**r['A'] * r['den'] for r in results))
    print('Designs',len(results),'points',sum(len(r['points']) for r in results))
    print(example)


if __name__ == '__main__':
    main()
