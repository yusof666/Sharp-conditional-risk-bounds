"""Independent forward audit counts + backwards support check without a harm cap.

    python -B check/verify_vertices.py
    python -B check/verify_vertices.py --score '+-0' 3 1 0 1 0 0

No imports from the main solver, model, protocol code or training data.
"""
from fractions import Fraction
from math import comb
from pathlib import Path
import argparse
import hashlib
import json


HERE = Path(__file__).resolve().parent


def score(z, A, a, L, u, q, m):
    """Return (R numerator, E numerator, sum of signed net gains) over C(A,a) sets."""
    if len(z) != A or not set(z) <= set('+-0') or not 0 < a < A:
        raise ValueError('A must be the history length with signs +-0 and 0 < a < A')
    if not (0 <= L < a and 1 <= u <= a-L and q >= 0 and 0 <= m <= A-a):
        raise ValueError('Inadmissible gate')
    # Each state records (audited gains, harms, ties) -> multiplicity.
    # Propagate the change from the last pass when a new one occurs. The
    # passing prefixes form an interval, so checking the parent is enough.
    r = e = net = P = D = 0
    state = {(0,0,0): 1}
    for j, mark in enumerate(z,1):
        dp = {}
        x, y, t = int(mark == '+'), int(mark == '-'), int(mark == '0')
        remaining = A-j
        completions = [comb(remaining, i) for i in range(a+1)]
        for (g,h,b), times in state.items():
            unseen = j-1-g-h-b
            G,H = P-g,D-h
            before = g >= u and unseen >= m   # h <= L by construction
            if unseen < A-a:
                k = (g,h,b)
                dp[k] = dp.get(k,0) + times
                if g >= u and unseen+1 >= m and (not before or x or y):
                    count = times * completions[a-g-h-b]
                    r += count * (not before)
                    prev = before and (G <= H or H > q)
                    after = G+x <= H+y or H+y > q
                    e += count * (after - prev)
                    net += count * (x-y + (0 if before else G-H))
            if g+h+b < a and h+y <= L:
                k = (g+x,h+y,b+t)
                dp[k] = dp.get(k,0) + times
                if not before and g+x >= u and unseen >= m:
                    count = times * completions[a-g-h-b-1]
                    r += count
                    e += count * (G <= H or H > q)
                    net += count * (G-H)
        P += x
        D += y
        state = dp
    assert 0 <= e <= r <= comb(A,a)
    return r,e,net


def audit_vectors(A,a,L,u,q,m):
    """Coefficient for a full history or appending a harm at an interior node.

    M = available non-harm/suffix positions, K = outstanding audits.
    For an interior node, the previous L reviewed harms and next reviewed harm
    are forced. Coverage can bind. Condition on i reviews among the preceding
    gains and ties without splitting ties across the suffix.
    """
    C = [[comb(k,l) for l in range(A+1)] for k in range(A+1)]
    def tail(M,K,p,need):
        if K < 0 or K > M:
            return 0
        return sum(C[p][g]*C[M-p][K-g] for g in range(max(need,K-M+p),min(K,p)+1))
    def final(P,D):
        r = e = 0
        for h in range(min(D,L)+1):
            multiplicity = C[D][h]
            w = tail(A-D,a-h,P,u)
            r += multiplicity*w
            H = D-h
            bad = w if H > q or P-H <= u else tail(A-D,a-h,P,P-H)
            e += multiplicity*bad
        return r,e
    # (P,D) denotes gain and harm counts before the next symbol.
    def on_harm(j,P,D):
        if D < L or P < u or j < m+L+u or a <= u+L:
            return 0,0
        H = D-L
        min_bad = u if H > q else max(u,P-H)
        k = a-L-1
        size = A-D-1
        if j >= m+a-1 or H >= m:
            w = tail(size,k,P,u)
            v = w if min_bad == u else tail(size,k,P,min_bad)
        else:
            k0 = j-D
            w = v = 0
            for i in range(max(u,k-(size-k0)), min(k,k0,j-m-L)+1):
                outside = C[size-k0][k-i]
                win = tail(k0,i,P,u)
                fail = win if min_bad == u else tail(k0,i,P,min_bad)
                w += outside*win
                v += outside*fail
        return C[D][L]*w,C[D][L]*v
    return final,on_harm


def supporting(design, vertices):
    """Bellman optimality check. Every harm count 0 through A is allowed."""
    A,a,L,u,q,m = (design[k] for k in ('A','a','L','u','q','m'))
    N = comb(A,a)
    pts = [(v['R'],v['E']) for v in vertices]
    assert pts[0] == (0,0) and pts[-1][0] == N
    slopes = [Fraction(s-y,z-x) for (x,y),(z,s) in zip(pts,pts[1:])]
    assert all(s > t for s,t in zip(slopes,slopes[1:]))
    slopes = sorted(set(slopes) | {Fraction(1,20),Fraction(0)})
    final,on_harm = audit_vectors(**design)
    def objective(pair):
        r,e = pair
        return [e*t.denominator-r*t.numerator for t in slopes]
    # Let j decrease from A to zero. Each state optimizes over suffixes of
    # length A-j, conditional only on prefix counts. Rows index harms,
    # columns gains. We keep the exact score separately in each direction.
    f = [[objective(final(P,D)) for P in range(A-D+1)] for D in range(A+1)]
    lookup = {}
    for j in range(A-1,-1,-1):
        g = []
        for D in range(j+1):
            row = []
            for P in range(j-D+1):
                # With automatic coverage, the coefficient does not depend
                # on j. This only caches counts and never truncates D.
                if j >= m+a-1 or D-L >= m:
                    key = P,D
                    if key not in lookup:
                        lookup[key] = objective(on_harm(j,P,D))
                    delta = lookup[key]
                else:
                    delta = objective(on_harm(j,P,D))
                row.append([max(x,y,z+w) for x,y,z,w in
                            zip(f[D][P],f[D][P+1],f[D+1][P],delta)])
            g.append(row)
        f = g
    values = f[0][0]
    for s,v in zip(slopes, values):
        assert v == max(y*s.denominator-x*s.numerator for x,y in pts), (design,s,v)
    # Normalize the supporting lines only here. Intersect with E=.05 R.
    # This works because every line is an upper bound and their pointwise
    # minimum is attained by mixtures along the edges.
    gamma = Fraction(1,20)
    roots = [Fraction(v,N)/(s.denominator*gamma-s.numerator)
             for s,v in zip(slopes, values) if s < gamma]
    cut = min(roots) if roots else None
    if cut is not None and cut > 1:
        cut = None
    return dict(slopes=list(map(str,slopes)), scaled_support=values,
                min_rate_5=None if cut is None else str(cut),
                all_states=comb(A+3,3))


def self_test():
    from random import Random
    from itertools import combinations
    rng = Random(47387)
    seen = 0
    rows = json.loads((HERE/'brute.json').read_bytes())
    upper = json.loads((HERE/'upper.json').read_bytes())
    for row,ext in zip(rows,upper,strict=True):
        design = {k:row[k] for k in ('A','a','L','u','q','m')}
        supporting(design,[{'R':r,'E':e} for r,e in ext['upper']])
        n,a,L,u,q,m = design.values()
        for _ in range(3):
            z = ''.join(rng.choices('0+-',k=n))
            r = e = net = 0
            for J in combinations(range(n),a):
                for j in range(n,0,-1):
                    obs = ''.join(z[i] for i in J if i<j)
                    h = ''.join(z[i] for i in range(j) if i not in J)
                    if obs.count('+')>=u and obs.count('-')<=L and len(h)>=m:
                        delta = h.count('+')-h.count('-')
                        r += 1
                        e += delta<=0 or h.count('-')>q
                        net += delta
                        break
            assert (r,e,net)==score(z,**design)
            seen += 1
    print('Full support directions verified on',len(rows),'designs, score checks',seen)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--score',nargs=7,metavar=('z','A','a','L','u','q','m'))
    parser.add_argument('--only-witnesses',action='store_true')
    parser.add_argument('--self-test',action='store_true')
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError('Enable assertions')
    if args.score:
        print(*score(args.score[0], *map(int,args.score[1:])))
        return
    if args.self_test:
        self_test()
        return
    source = HERE.parent/'results'/'vertices.json'
    raw = source.read_bytes()
    report = dict(sha256=hashlib.sha256(raw).hexdigest(), validation={})
    for name, entry in json.loads(raw).items():
        design = entry['design']
        assert entry['den'] == comb(design['A'],design['a'])
        vs = entry['vertices']
        rows = []
        for v in vs:
            r,e,net = score(v['history'], **design)
            assert r == v['R'] and e == v['E']
            rows.append(dict(r=r,e=e,net=net))
        print(name,len(rows),'witnesses passed',flush=True)
        audit = dict(design=design,witnesses=rows)
        if not args.only_witnesses:
            proof = supporting(design,vs)
            assert proof['min_rate_5'] == entry['min_rate_5']
            audit.update(proof)
            print(name,len(proof['slopes']),'supports passed',flush=True)
        report['validation'][name] = audit
    if not args.only_witnesses:
        (HERE/'verified.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf8',newline='\n')


if __name__=='__main__':
    main()
