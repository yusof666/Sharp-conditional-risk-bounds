"""Independent diagnostics. Verify in a closed directory using Python -I -S -B check.py --verify.
Construct an LP for a separate monotone majorant at every pilot count.
Only candidate generation needs SciPy. All reported bounds are rationally checked.
"""
from fractions import Fraction as Q
from math import comb
from pathlib import Path
import argparse
import json
import sys

HERE = Path(__file__).resolve().parent
if not __debug__:
    raise RuntimeError('Verification requires assertions. Run without -O.')


def tails(n, p):
    """Inclusive P(X>=i), 0<=i<=n+1, as common-denominator integers."""
    a, b = p.numerator, p.denominator
    c = [0] * (n+2)
    for i in range(n, -1, -1):
        c[i] = c[i+1] + comb(n, i) * a**i * (b-a)**(n-i)
    assert c[0] == b**n
    return c


def np_power(n, null, alternative, alpha=Q(1, 20)):
    a, b = tails(n, null), tails(n, alternative)
    h = max(j for j, v in enumerate(a) if v > alpha*a[0])
    w = (alpha*a[0]-a[h+1])/(a[h]-a[h+1])
    power = (b[h+1] + w*(b[h]-b[h+1])) / b[0]
    return dict(n=n, boundary=h, reject_at_boundary=float(w),
                randomized=float(power), deterministic=b[h+1]/b[0]), power


def fixed_list():
    miss6 = Q(comb(124, 53), comb(130, 53))
    release = sum(Q(comb(5, j)*comb(125, 53-j), comb(130, 53)) for j in range(4))
    return dict(false_lower_bound=float(miss6), certified_R=float(release))


def laws(t, independent):
    """Null CDFs for even t, rho=1/2. No imports from the project."""
    assert t % 2 == 0
    m = t//2
    yield [Q(int(h>=m)) for h in range(t+1)]
    for i in range(m):
        for j in range(m+1, t+1):
            p = Q(m-i, j-i)
            if independent:
                y = tails(j-i, p)
                yield [Q(0) if h<i else Q(1)-Q(y[min(h-i+1, len(y)-1)], y[0])
                       for h in range(t+1)]
            else:
                yield [Q(0) if h<i else 1-p if h<j else Q(1) for h in range(t+1)]


def build(n, k, s, independent):
    t = n-k
    H = [[Q(0)]*((k-s+1)*(t+1)) for _ in range(n-s+1)]
    for i in range(s, k+1):
        for j in range(t+1):
            # P(S=i|M=i+j). Use pilot indexing, not the dual partition formula.
            z = Q(comb(i+j, i) * comb(n-i-j, k-i), comb(n, k))
            for h in range(j, t+1):
                H[i+j-s][(i-s)*(t+1)+h] = z
    return H, list(laws(t, independent))


def deterministic(n,k,s):
    """Bad complement for a binary adversary with M=s+t/2 successes."""
    t = n-k
    assert t % 2 == 0 and 1<=s<=k
    m = s+t//2
    return sum((Q(comb(m,i)*comb(n-m,k-i), comb(n,k)) for i in range(s,k+1)),Q(0))


def candidate(H, B, blocks):
    if len(HERE.parents)>1 and (HERE.parents[1]/'dep').is_dir():
        sys.path.insert(0, str(HERE.parents[1]/'dep'))
    import numpy as np
    from scipy.optimize import linprog
    from scipy.sparse import csr_matrix, vstack, hstack, kron, eye
    hh, bb = (csr_matrix(np.array(v, dtype=float)) for v in (H,B))
    uu = kron(eye(blocks), bb)
    z = vstack([hstack([hh, -np.ones((len(H), 1))]),
                hstack([-uu, np.zeros((uu.shape[0], 1))])])
    sol = linprog(np.r_[np.zeros(hh.shape[1]), 1.], A_ub=z,
                  b_ub=np.r_[np.zeros(len(H)), -np.ones(uu.shape[0])], method='highs',
                  options={'primal_feasibility_tolerance': 1e-9, 'dual_feasibility_tolerance': 1e-9})
    assert sol.success, sol.message
    def pos(x): return [max(0, round(float(v)*10**10)) for v in x]
    y = -sol.ineqlin.marginals
    return {'primal': pos(sol.x[:-1]), 'alt': [1+v for v in pos(y[:len(H)])], 'null': pos(y[len(H):])}


def dot(u, v):
    assert len(u) == len(v)
    return sum((a*b for a,b in zip(u,v) if a and b), Q(0))


def verify(n,k,s,independent,witness=None):
    t = n-k
    prior = deterministic(n,k,s-1)
    # A=130, a=53, u=14. Replacing each 1 by 90 gains and 40 ties
    # makes the leftover mean strictly below 1/2 on all bad binary splits.
    r = 1-Q(comb(90,13),comb(130,53))
    strict = prior*r**k
    assert Q(1,20)<strict<prior
    base = dict(N=n,k=k,s=s,independent=independent,prev_binary=float(prior),
                prev_binary_exact=str(prior),prev_strict_lower=float(strict),
                prev_strict_lower_exact=str(strict))
    if s==k+1:
        assert witness is None
        return dict(**base,binary=0.,lower=0.,upper=0.,lower_exact="0",upper_exact="0",
                    witness=None,abstain=True)
    H, B = build(n,k,s,independent)
    w = candidate(H, B, k-s+1) if witness is None else witness
    a, b, x = (w[key] for key in ('alt','null','primal'))
    assert all(type(v)==int and v>=0 for v in a+b+x)
    assert sum(a)>0 and sum(b)>0 and len(a)==len(H) and len(b)==len(B)*(k-s+1)
    exposure = max(dot(h,x) for h in H)
    signal, lower = None, None
    for g in range(k-s+1):
        block = x[g*(t+1):(g+1)*(t+1)]
        c = b[g*len(B):(g+1)*len(B)]
        lo = min(dot(row,block) for row in B)
        signal = lo if signal is None else min(signal,lo)
        for h in range(t+1):
            den = dot(c,[row[h] for row in B])
            if den:
                num = dot(a,[row[g*(t+1)+h] for row in H])
                z = num * sum(b) / (den * sum(a))
                lower = z if lower is None else min(z,lower)
    assert signal>0
    upper = exposure/signal
    binary = deterministic(n,k,s)
    assert binary==sum(H[t//2][(i-s)*(t+1)+t//2] for i in range(s,k+1))
    assert max(binary,lower)<=upper
    if (n,k,s,independent)==(40,20,16,False):
        assert lower>Q(1,20)
    else:
        assert upper<=Q(1,20)
    return dict(**base,binary=float(binary),binary_exact=str(binary),abstain=False,
                lower=float(lower),upper=float(upper),lower_exact=str(lower),upper_exact=str(upper),witness=w)


def main():
    args=argparse.ArgumentParser()
    group=args.add_mutually_exclusive_group(required=True)
    group.add_argument('--verify',action='store_true',help='verify checks.json using only the standard library')
    group.add_argument('--solve',action='store_true',help='recompute LP witnesses and replace checks.json')
    options=args.parse_args()
    output = HERE/'checks.json'
    old = json.loads(output.read_text('utf8'))['split'] if options.verify else None
    if options.verify: assert len(old)==19
    split = []
    for n,k,s in [(60,10,9), (60,20,16), (60,30,23), (60,40,31), (60,50,41),
                  (12,8,9), (20,10,10), (40,20,16), (80,40,29), (100,50,35)]:
        for pb in ([True] if s==k+1 else [False, True]):
            if options.verify and s<=k: assert old[len(split)]['witness'] is not None
            z = verify(n,k,s,pb,old[len(split)]['witness'] if old else None)
            if old: assert z==old[len(split)]
            print(n,k,s,'PB' if pb else 'mean', z['prev_binary'], z['lower'],z['upper'],flush=True)
            split.append(z)
    r = Q(6801003, 10000000)
    power = []
    for n in range(1, 60):
        row, val = np_power(n, Q(1,2), r)
        if n==1 or n==49 or (val>=Q(4,5) and len(power)==1): power.append(row)
    assert [r['n'] for r in power]==[1,46,49]
    obj = dict(split=split, fixed_list=fixed_list(), iid=power)
    print(obj['fixed_list'], obj['iid'])
    if old: assert obj==json.loads(output.read_text('utf8'))
    else: output.write_text(json.dumps(obj,indent=1)+'\n',encoding='utf8',newline='\n')


if __name__=='__main__':
    main()
