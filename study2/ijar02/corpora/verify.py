"""Independent replication via forward prefix increments and weighted ranks.

From ijar02/, 'python -B corpora/verify.py' runs synthetic tests only.
Run 'python -B corpora/verify.py --run' after reveal and transfer.py.
No questions, source files, labels, model scores or other solvers are read.
"""
import argparse
import csv
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from math import comb, isclose, lcm
from pathlib import Path
from random import Random
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT/'fresh/results'
A, a, L, u0, q, m = 130, 53, 3, 13, 15, 20
D, B = comb(A,a), 2000
ARMS = {'loose':(3,13), 'exact':(3,14), 'mid':(3,15), 'scalar':(3,16), 'resize':(4,16)}
CORPORA = ('sciq','logiqa')
TAGS = ('q17','phi')
PAIRS = ('exact-random','exact-scalar','exact-same','joint-same','joint-exact','resize-exact')


class Forward:
    """Five gates, exact numerators for release, unsafe release and automatic net.

    The supported gains thresholds are u0,...,u0+3 for h<=L, and u0+3 for
    h<=L+1. The contribution of an audit mask follows the current prefix
    while passing and freezes once the harm limit is exceeded. It becomes
    active either on a reviewed gain or upon attaining minimum coverage.
    """
    def __init__(self,n=A,k=a,l=L,u=u0,cap=q,minimum=m):
        self.n,self.k,self.l,self.u,self.q,self.m = n,k,l,u,cap,minimum
        self.C = [[comb(i,j) for j in range(k+1)] for i in range(n+1)]
        self.completions = lru_cache(None)(self.completions)
        self.increment = lru_cache(None)(self.increment)

    def completions(self,j,t,gh,review):
        # j preceding positions with t ties. Audits among non-ties are fixed.
        # b audits can be placed among these ties or in the unrestricted suffix.
        b = self.k - gh - review
        s = self.n-j-1
        if b<0 or b>s+t:
            return 0,0
        limit = j-gh-self.m
        low, high = max(0,b-s),min(b,t)
        if limit>=high:
            return self.C[t+s][b],0
        if limit+1<low:
            return 0,0
        # Return counts with coverage already sufficient and exactly one short.
        ct, cs = self.C[t],self.C[s]
        return (sum(ct[i]*cs[b-i] for i in range(low,limit+1)),
                ct[limit+1]*cs[b-limit-1])

    def increment(self,p,d,t,x):
        j = p+d+t
        R,E,N = [0]*5,[0]*5,[0]*5
        for h in range(min(d,self.l+1)+1):
            low = self.u + 3*(h>self.l)
            for g in range(low-int(x==1),min(p,self.k-h,j+1-self.m-h)+1):
                multiplicity = self.C[p][g]*self.C[d][h]
                H = d-h
                value = p-g-H
                was_bad = value<=0 or H>self.q
                upto = min(g-self.u,3)
                if x==1 and g<=self.u+2:
                    # A reviewed positive moves the threshold g+1 into range.
                    count = multiplicity*self.completions(j,t,g+h,1)[0]
                    targets = (upto+1,) if h<=self.l else ()
                    if upto==2:
                        targets += (4,)
                    for i in targets:
                        R[i] += count
                        E[i] += count*was_bad
                        N[i] += count*value
                if g<low:
                    continue
                # Unreviewed x changes the current payoff, or activates it
                # for the first time when coverage was one position short.
                active,edge = self.completions(j,t,g+h,0)
                if not edge and (not active or not x):
                    continue
                now_bad = value+x<=0 or H+int(x<0)>self.q
                r = multiplicity*edge
                e = multiplicity*(active*(now_bad-was_bad)+edge*now_bad)
                net = multiplicity*(active*x+edge*(value+x))
                targets = range(upto+1) if h<=self.l else ()
                for i in targets:
                    R[i] += r
                    E[i] += e
                    N[i] += net
                if upto==3:
                    R[4] += r
                    E[4] += e
                    N[4] += net
        return tuple(zip(R,E,N))

    def counts(self,z):
        totals = [[0,0,0] for _ in range(5)]
        if len(z)<self.n:
            return totals
        p = d = 0
        for j,x in enumerate(z[:self.n]):
            if (p+int(x==1)>=self.u and j+1>=self.u+self.m
                    and (x!=0 or j<self.m+self.k)):
                # Once coverage is automatic, extra ties may be moved to
                # the suffix, which reduces the number of memoized states.
                t = j-p-d
                if j>=self.m+self.k:
                    t = max(0,self.m+self.k-p-d)
                for row,(r,e,v) in zip(totals,self.increment(p,d,t,x)):
                    row[0] += r
                    row[1] += e
                    row[2] += v
            p += int(x==1)
            d += int(x==-1)
        return totals


def first(z,positions,L,u,cap=q,minimum=m):
    # Only for a full candidate list.
    audited = set(positions)
    result = (0,0,0,0)
    g = h = r = H = value = 0
    for i,x in enumerate(z,1):
        if i-1 in audited:
            g += x==1
            h += x==-1
        else:
            r += 1
            value += x
            H += x==-1
        if g>=u and h<=L and r>=minimum:
            result = i,value,H,int(value<=0 or H>cap)
    return result


class Ranking:
    def __init__(self,W,U,changed,group,sign):
        self.n = len(W)
        assert W.shape == changed.shape == group.shape == sign.shape == (self.n,)
        assert U.shape==(self.n,2) and np.isfinite(W).all() and np.isfinite(U).all()
        assert np.isin(changed,[0,1]).all() and np.isin(sign,[-1,0,1]).all()
        self.changed = changed.astype(bool)
        self.group = group.astype(np.int64)
        self.G = int(self.group.max())+1
        assert np.array_equal(self.group,group)
        assert np.array_equal(np.unique(group),np.arange(self.G))
        self.sign = sign.astype(np.int64)
        self.Worder = np.lexsort((-np.arange(self.n),W))[::-1]
        self.U = U

    def rank(self,multiplicity):
        # Select 2000 by cumulative multiplicities. A final tie can be
        # partially selected. Restrict adoption ranking to changed copies.
        mass = multiplicity[self.group[self.Worder]]
        counts = np.diff(np.minimum(np.cumsum(mass),2000),prepend=0)
        request = np.repeat(self.Worder,counts)
        assert len(request)==2000
        take = np.zeros_like(counts)
        take[self.Worder] = counts
        ids = np.flatnonzero(self.changed & (take>0))
        weight = np.zeros(len(ids),dtype=np.int64)
        for coef,col in zip((1,3),self.U[ids].T,strict=True):
            order = np.argsort(col)
            sorted_col = col[order]
            mass = np.r_[0,np.cumsum(take[ids[order]])]
            smaller = mass[sorted_col.searchsorted(col,side='left')]
            at_most = mass[sorted_col.searchsorted(col,side='right')]
            weight += coef*(smaller+at_most)
        best = ids[np.lexsort((ids,-weight))]
        return request,np.repeat(best,take[best])


def frequencies(G,seed,n):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        sampled = np.sort(rng.integers(0,G,G))
        yield np.diff(sampled.searchsorted(np.arange(G+1)))


def checkclose(x,y):
    assert isclose(float(x),float(y),abs_tol=2e-11,rel_tol=0), (x,y)


def tests():
    rng = np.random.default_rng(2721)
    for n,k,l,u,cap,minimum in [(13,6,1,1,1,2),(15,7,2,1,0,5),(14,6,1,2,3,1)]:
        f = Forward(n,k,l,u,cap,minimum)
        for rep in range(5):
            z = rng.integers(-1,2,n).tolist()
            z[:rep*3] = [1]*(rep*3)
            observed = f.counts(z)
            for i,(L,v) in enumerate([(l,u+d) for d in range(4)]+[(l+1,u+3)]):
                r = e = net = 0
                for sample in combinations(range(n),k):
                    width,x,_,unsafe = first(z,sample,L,v,cap,minimum)
                    r += int(width>0)
                    e += unsafe
                    net += x
                assert [r,e,net]==observed[i], (z,i,observed[i],r,e,net)
    big = Forward()
    assert big.counts([1]*A)==[[D,0,(A-a)*D]]*5
    assert big.counts([1]*(A-1))==big.counts([-1]*A)==[[0]*3]*5
    from bisect import bisect_left,bisect_right
    for frac in (0,.055,.17,1):
        n = 2433
        group = np.arange(n)%601
        W = rng.integers(-16,16,n)
        U = rng.integers(-4,7,(n,2))
        changed = rng.random(n)<frac
        r = Ranking(W,U,changed,group,rng.integers(-1,2,n))
        for co in frequencies(r.G,110,3):
            req,adopt = r.rank(co)
            pool = [i for i in range(n) for _ in range(co[group[i]])]
            expected = sorted(pool,key=lambda i:-int(W[i]))[:2000]
            assert req.tolist()==expected
            eligible = sorted(i for i in expected if changed[i])
            cols = [sorted(U[eligible,j].tolist()) for j in (0,1)]
            def mid(j,i):
                x = U[i,j]
                return bisect_left(cols[j],x)+bisect_right(cols[j],x)
            assert adopt.tolist()==sorted(eligible,key=lambda i:-mid(0,i)-3*mid(1,i))
    print('Synthetic masks, copy ranks, ties, truncation and shortages passed.',flush=True)


def weights(spec):
    names = {rule:arm for arm,rule in ARMS.items()}
    w = {names[r['L'],r['u']]:Fraction(r['weight']) for r in spec['mix']}
    assert sum(w.values())==1 and min(w.values())>=0
    return w


def sampled(w,i):
    total = lcm(*(p.denominator for p in w.values()))
    j = Random(180503+i).randrange(total)
    acc = 0
    for arm,p in w.items():
        acc += int(total*p)
        if j<acc:
            return arm
    raise AssertionError('Weight sum')


def quantiles(xs,den):
    vals = sorted(xs)
    out = []
    for k in (1,20,39):
        l,r = divmod((len(vals)-1)*k,40)
        out.append(((40-r)*vals[l]+r*vals[l+1])/(40*den))
    return out


def verify_comparisons(laws,arms,draws,reference):
    out = {}
    for pair in PAIRS:
        left,right = pair.split('-')
        w = [laws[left].get(k,0)-laws[right].get(k,0) for k in ARMS]
        den = lcm(*(p.denominator for p in w))
        coef = [int(x*den) for x in w]
        means = [0]*B
        ref = reference[pair]
        by = {}
        for name,entries in draws.items():
            nums = [sum(c*x for c,x in zip(coef,row,strict=True)) for row in entries]
            by[name] = quantiles(nums,D*den)
            for observed,expected in zip(by[name],ref['by'][name],strict=True):
                checkclose(observed,expected)
            for i,x in enumerate(nums):
                means[i] += x
        qs = quantiles(means,4*D*den)
        for observed,expected in zip(qs,ref['quantiles'],strict=True):
            checkclose(observed,expected)
        passes = arms[left]['all'] and arms[right]['all'] and qs[0]>0
        diff = arms[left]['net']-arms[right]['net']
        checkclose(diff,ref['difference'])
        assert passes==ref['passes']
        # A very small positive exact difference may round to zero after
        # subtracting two large floating-point numbers. Record both signs.
        positive = sum(x>0 for x in means)
        small = sum(abs(x)/(4*D*den)<2e-11 for x in means)
        assert abs(positive-ref['positive'])<=small
        out[pair] = dict(difference=diff,quantiles=qs,passes=passes,by=by,
                         positive=positive,reported_positive=ref['positive'],
                         near_zero=small)
    return out


def run():
    if not (RESULTS/'summary.json').is_file():
        raise RuntimeError('Wait for full reveal and transfer.py to finish.')
    sources = {}
    def path(name):
        f = RESULTS/name
        sources[name] = sha256(f.read_bytes()).hexdigest()
        return f
    def read(name):
        return json.loads(path(name).read_bytes())
    lock,scored = read('lock.json'),read('scored.json')
    partial,decisions = read('partial.json'),read('decisions.json')
    if 'protocol' in lock:
        protocol = read('protocol.json')
        assert sources['protocol.json']==lock['protocol']
        assert protocol['rules']=={arm:[A,*rule] for arm,rule in ARMS.items()}
    else:
        assert lock['schema']=='ijar02-ordinal-v1'
        assert set(lock)=={'schema','policies','ordinal','scores','pos','stats'}
        protocol = None
    assert sources['lock.json']==partial['lock']
    assert sources['partial.json']==decisions['partial']
    assert sources['decisions.json']==scored['decisions']
    counts,draws,summary = read('counts.json'),read('draws.json'),read('summary.json')
    with path('profiles.csv').open(encoding='utf8',newline='') as f:
        records = {(row['profile'],row['arm']):row for row in csv.DictReader(f)}
    laws = {arm:{arm:Fraction(1)} for arm in ARMS}
    for arm,file in [('random','scalar'),('same','same50'),('joint','joint50')]:
        name = '../../baseline/'+file+'.json'
        data = read(name)
        spec = data['1/2/randomized'] if arm=='random' else data
        if protocol is not None:
            assert sources[name]==protocol['hashes']['../baseline/'+file+'.json']
        else:
            rows = [[x['L'],x['u'],str(Fraction(x['weight']))] for x in spec['mix']]
            compact = json.dumps(rows,separators=(',',':')).encode()
            assert sha256(compact).hexdigest()==lock['policies'][arm]
        laws[arm] = weights(spec)
    assert laws['random']==dict(mid=Fraction(6422811739366906520084315903984,15550360685762247915439685936915),
                                scalar=Fraction(9127548946395341395355370032931,15550360685762247915439685936915))
    nms = [c+'_'+tag for c in CORPORA for tag in TAGS]
    assert set(nms)==set(draws)==set(lock['scores'])==set(counts)
    assert len(records)==len(nms)*len(laws)
    solver = Forward()
    short = dict.fromkeys(nms,0)
    samples = {name:[] for name in nms}
    report = {}
    for corpus_id,corpus in enumerate(CORPORA,1):
        pos = sorted(np.random.default_rng([20271209,corpus_id,A]).permutation(A)[:a].tolist())
        assert pos==lock['pos'][corpus]
        models = {}
        for tag in TAGS:
            name = corpus+'_'+tag
            f,z = name+'.npz','marks_'+name+'.npz'
            with np.load(path(f),allow_pickle=False) as h,np.load(path(z),allow_pickle=False) as marks:
                model = Ranking(h['W'],h['U'],h['changed'],h['group'],marks['sign'])
            assert sources[f]==lock['ordinal'][name] and sources[z]==scored['marks'][name]
            assert model.n==8001 and model.G==lock['stats'][corpus]['groups']
            assert (model.sign[~model.changed]==0).all()
            models[name] = model
            assert set(draws[name])==set(ARMS) and all(len(v)==B for v in draws[name].values())
            req,ids = model.rank(np.ones(model.G,dtype=np.int64))
            meta = lock['scores'][name]
            assert req.tolist()==meta['request'] and ids[:A].tolist()==meta['order']
            assert len(ids)==meta['available']
            signs = model.sign[ids[:A]].tolist()
            if len(ids)>=A:
                assert [signs[j] for j in pos]==partial['marks'][name]
            else:
                assert name not in partial['marks']
            raw = dict(zip(ARMS,solver.counts(signs),strict=True))
            outcomes = {}
            for arm,(l,u) in ARMS.items():
                c = counts[name][arm]
                assert raw[arm]==[c[k] for k in ('r','e','net')], (name,arm)
                outcomes[arm] = first(signs,pos,l,u) if len(signs)==A else (0,0,0,0)
                assert outcomes[arm][0]==decisions['widths'][name][arm]
            report[name] = {}
            for arm,w in laws.items():
                chosen = sampled(w,nms.index(name))
                row = records[name,arm]
                assert row['first']==chosen
                outcome = outcomes[chosen]
                assert outcome==tuple(int(row[k]) for k in ('width','first_net','first_harm','first_bad'))
                r,e,net = (sum(p*raw[k][i] for k,p in w.items())/D for i in range(3))
                for actual,k in zip((r,e,net),('r','e','net')):
                    checkclose(actual,row[k])
                if r:
                    checkclose(e/r,row['conditional'])
                else:
                    assert not row['conditional']
                assert row['cert_premise']==str(2*r>=1) and row['realized_safe']==str(r>0 and 20*e<=r)
                report[name][arm] = dict(r=float(r),e=float(e),net=float(net),first=chosen,decision=outcome,
                    conditional=float(e/r) if r else None,qualified=2*r>=1 and 20*e<=r)
        one,two = models.values()
        assert np.array_equal(one.group,two.group)
        for b,co in enumerate(frequencies(one.G,2604170+corpus_id,B)):
            for name,model in models.items():
                _,ids = model.rank(co)
                short[name] += int(len(ids)<A)
                base = solver.counts(model.sign[ids[:A]].tolist())
                vals = [row[2] for row in base]
                for arm,x in zip(ARMS,vals,strict=True):
                    assert x/D==draws[name][arm][b], (name,arm,b,x/D,draws[name][arm][b])
                samples[name].append(vals)
        print(corpus,B,'paired article resamples verified for all gates and both readers.',flush=True)
    assert short==summary['short']
    arms = {}
    for arm in laws:
        rows = [report[n][arm] for n in nms]
        arms[arm] = {k:sum(row[k] for row in rows)/4 for k in ('r','e','net')}
        arms[arm]['all'] = all(row['qualified'] for row in rows)
        for k in ('r','e','net'):
            checkclose(arms[arm][k],summary['arms'][arm][k])
        assert arms[arm]['all']==summary['arms'][arm]['all']
    contrasts = verify_comparisons(laws,arms,samples,summary['differences'])
    out = dict(inputs=sources,denominator=D,profiles=report,arms=arms,short=short,
               draws_checked=B*len(nms),component_values_checked=B*len(nms)*len(ARMS),
               differences=contrasts)
    dst = ROOT/'results/check_fresh.json'
    dst.parent.mkdir(exist_ok=True)
    payload = (json.dumps(out,allow_nan=False,indent=2)+'\n').encode()
    if not dst.exists():
        with dst.open('xb') as f:
            f.write(payload)
    assert dst.read_bytes()==payload
    print('Verified all mixes and paired comparisons.',contrasts['exact-random'])


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Verification requires assertions.')
    parser = argparse.ArgumentParser()
    parser.add_argument('--run',action='store_true',help='verify fully revealed result files')
    options = parser.parse_args()
    tests()
    if options.run:
        run()

