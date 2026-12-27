"""Independent numerical replication of the two 130-candidate arms.

python -B check/verify_fresh.py         # synthetic tests only, no study file reads
python -B check/verify_fresh.py --run   # AFTER reveal and recheck.py only
"""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
import json
from math import comb, isclose
from pathlib import Path
import numpy as np
from verify_vertices import score

HERE = Path(__file__).resolve().parent
A, a, L, q, m = 130, 53, 3, 15, 20
D = comb(A,a)
B = 2000
C = [[comb(n,k) for k in range(a+1)] for n in range(A+1)]
ARMS = {'exact':14,'scalar':16}
CORPORA = {'test_new':1,'test_ext':2}


@lru_cache(None)
def ways(j,t,gh,review):
    """Counts of completing audit masks for previous coverage >=20 and ==19.

    There are t ties among j previous positions and A-j-1 unrestricted future
    positions. Previous audited non-ties have already been chosen.
    """
    b = a-gh-review
    s = A-j-1
    if b > s+t:
        return 0,0
    # Count by how many future positions must be reviewed for prior coverage.
    low = a-review-j+m
    edge = low-1
    boundary = C[s][edge]*C[t][b-edge] if max(0,b-t)<=edge<=min(s,b) else 0
    if low <= max(0,b-t):
        return C[t+s][b],boundary
    return sum(C[s][i]*C[t][b-i] for i in range(low,min(s,b)+1)), boundary


def uplift(z):
    """Integer sum of sharp minus scalar net corrections, via prefix updates.

    Until the fourth audited harm, the payoff difference after any prefix is
    its unreviewed net on {14<=g<=15, coverage>=20}, zero otherwise. After
    the fourth reviewed harm the difference freezes. Sum changes from one
    prefix to the next, without locating the final pass or handling a
    separate terminal case.
    """
    if len(z) < A:
        return 0
    p = d = t = total = 0
    for j,x in enumerate(z[:A]):
        if p >= 13 and j >= 33:
            gp = C[p]
            for h in range(min(L,d)+1):
                dh = C[d][h]
                # Unreviewed item: either a one-step change to an active net,
                # or the first covered prefix, which contributes its whole net.
                for g in (14,15):
                    if gp[g]:
                        old, edge = ways(j,t,g+h,0)
                        total += gp[g]*dh*(x*old + (p-d-g+h+x)*edge)
                # A reviewed gain crosses into or out of the interval.
                # Reviewed ties or harms leave the difference unchanged.
                if x==1:
                    entry = gp[13] * (p-d-13+h)*ways(j,t,13+h,1)[0]
                    exit_ = gp[15] * (p-d-15+h)*ways(j,t,15+h,1)[0]
                    total += dh*(entry-exit_)
        p += x==1
        d += x==-1
        t += x==0
    return total


class Ranking:
    """Weighted order statistics on unique rows. Copies remain adjacent."""
    def __init__(self,W,U,changed,sign,group):
        self.n = len(W)
        assert W.shape == group.shape == sign.shape == changed.shape == (self.n,)
        assert np.isfinite(W).all() and U.shape[0]==self.n and U.shape[1]>=2
        assert np.isfinite(U).all() and np.isin(changed,[0,1]).all()
        assert np.isin(sign[changed.astype(bool)],[-1,0,1]).all()
        self.group = group.astype(np.int64)
        assert np.array_equal(group,self.group) and self.group.min()==0
        self.G = int(self.group.max())+1
        self.changed = changed.astype(bool)
        self.sign = sign.astype(np.int64)
        self.wp = np.lexsort((-np.arange(self.n),W))[::-1]
        self.U = U[:,:2]

    def rank(self,counts,full=False):
        # Allocate ranks by multiplicity, trimming the final row partway if needed.
        masses = counts[self.group[self.wp]]
        ends = np.cumsum(masses)
        calls = np.diff(np.minimum(ends,2000),prepend=0)
        request = np.repeat(self.wp,calls) if full else None
        multiplicity = np.zeros(self.n,dtype=np.int64)
        multiplicity[self.wp] = calls
        ids = np.flatnonzero(self.changed & (multiplicity>0))
        criterion = np.zeros(len(ids),dtype=np.int64)
        # A tied midrank is (weighted count below + weighted count at or below + 1)/2.
        # The common +1 and factor of two do not change ordering.
        for coef,scores in zip((1,3),self.U[ids].T):
            order = np.argsort(scores)
            val = scores[order]
            total = np.cumsum(multiplicity[ids[order]])
            ranks = np.concatenate(([0],total))
            left = np.searchsorted(val,scores,'left')
            right = np.searchsorted(val,scores,'right')
            criterion += coef*(ranks[left]+ranks[right])
        best = ids[np.lexsort((ids,-criterion))]
        adopted = np.repeat(best,multiplicity[best])
        return request, adopted

    def marks(self,ids):
        return self.sign[ids[:A]].tolist()


def realized(z,positions,u):
    if len(z)<A:
        return (0,0,0,0)
    reviewed = np.zeros(A,dtype=bool)
    reviewed[positions] = True
    z = np.asarray(z[:A])
    g = np.cumsum(reviewed & (z==1))
    h = np.cumsum(reviewed & (z==-1))
    passed = np.flatnonzero((g>=u)&(h<=L)&(np.cumsum(~reviewed)>=m))
    if not len(passed):
        return (0,0,0,0)
    w = int(passed[-1])+1
    delta = z[:w][~reviewed[:w]]
    r = int(delta.sum())
    H = int((delta<0).sum())
    return (w,r,H,int(r<=0 or H>q))


def evaluate(z,u):
    if len(z)<A:
        return 0,0,0
    return score(''.join({1:'+',0:'0',-1:'-'}[v] for v in z[:A]),A,a,L,u,q,m)


def interval(values,den):
    # Exact interpolation using percentiles 1/40, 20/40 and 39/40.
    vals = sorted(values)
    out = []
    for k in [1,20,39]:
        i,left = divmod((len(vals)-1)*k,40)
        out.append(((40-left)*vals[i]+left*vals[i+1])/(40*den))
    return out


def checkclose(actual,expected):
    assert isclose(actual,expected,rel_tol=0,abs_tol=1e-10), (actual,expected)


def masses(G,seed,n):
    rng = np.random.default_rng(seed)
    for _ in range(n):
        picked = np.sort(rng.integers(0,G,G))
        boundary = np.searchsorted(picked,np.arange(G+1))
        yield np.diff(boundary)


def self_test():
    rng = np.random.default_rng(2387)
    for i in range(22):
        x = rng.choice([1,-1,0],A,p=[.44,.15,.41]).tolist()
        if i<8:
            x[:i*9] = [1]*(i*9)
            x[-20:] = [0]*20
        if i==8:
            x = [1]*A
        if i==9:
            x = [1]*14+[0]*(A-14)
        if i==10:
            x = [1]*15+[0]*23+[-1]*14+[1]*(A-52)
        if i==11:
            x = [1]*15+[-1]*15+[0]*(A-30)
        assert uplift(x)==evaluate(x,14)[2]-evaluate(x,16)[2]
    assert uplift([1]*129) == 0
    for k in (0,1,2):
        n = 2381
        group = np.arange(n)%557
        w = rng.integers(0,10,n)
        U = rng.integers(0,113,(n,2))
        changed = rng.random(n)<[0,.11,1][k]
        sign = rng.integers(-1,2,n)
        rank = Ranking(w,U,changed,sign,group)
        for co in masses(rank.G,37,3):
            req,ids = rank.rank(co,full=True)
            expanded = [i for i in range(n) for _ in range(co[group[i]])]
            selected = sorted(expanded,key=lambda i:-int(w[i]))[:2000]
            assert req.tolist()==selected
            candidates = sorted(i for i in selected if changed[i])
            def twice_rank(score,vals):
                return sum(1+(v<score) for v in vals if v<=score)
            from bisect import bisect_left,bisect_right
            columns = [sorted(U[candidates,j].tolist()) for j in (0,1)]
            def val(i,j):
                v = int(U[i,j])
                s = columns[j]
                r = bisect_left(s,v)+bisect_right(s,v)
                if i % 131 == 0:
                    assert r == twice_rank(v,s)
                return r
            expect = sorted(candidates,key=lambda i:-val(i,0)-3*val(i,1))
            assert ids.tolist()==expect
    numbers = rng.integers(-500,500,B).tolist()
    assert np.allclose(interval(numbers,1),np.percentile(numbers,[2.5,50,97.5]))
    print('Synthetic prefix deltas, copies, ties, budget, short lists and percentiles passed.',flush=True)


def run(R):
    if not (R/'comparison.json').is_file():
        raise RuntimeError('Run only after the full study reveal and analysis.')
    sources = {}
    def source(name):
        path = R/name
        sources[name] = sha256(path.read_bytes()).hexdigest()
        return path
    def read(name):
        return json.loads(source(name).read_bytes())
    lock = read('lock.json')
    scorebook = read('scored.json')
    counts = read('counts.json')
    audit = read('comparison.json')
    prior = read('draws.json')
    with source('profiles.csv').open(encoding='utf8',newline='') as f:
        rows = {(r['profile'],r['rule']):r for r in csv.DictReader(f)}
    assert audit['bootstrap']==B
    resampled, profile, short = {},{},{}
    qualifies = True
    contrast = 0
    for corpus,idx in CORPORA.items():
        pos = np.sort(np.random.default_rng(np.random.SeedSequence([151062,idx,A])).permutation(A)[:a])
        assert pos.tolist()==lock['pos'][corpus][str(A)]
        models = {}
        for name in (corpus+'_q17',corpus+'_phi'):
            ff,mm = source(name+'.npz'),source('marks_'+name+'.npz')
            assert sources[ff.name]==lock['ordinal'][name] and sources[mm.name]==scorebook['marks'][name]
            with np.load(ff,allow_pickle=False) as f,np.load(mm,allow_pickle=False) as sf:
                rank = Ranking(f['W'],f['U'],f['changed'],sf['sign'],f['group'])
            req,ids = rank.rank(np.ones(rank.G,dtype=np.int64),full=True)
            assert len(req)==2000 and req.tolist()==lock['scores'][name]['request']
            assert ids[:160].tolist()==lock['scores'][name]['order']
            z = rank.marks(ids)
            profile[name] = {}
            for arm,u in ARMS.items():
                r,e,net = evaluate(z,u)
                expected = counts[name][arm]
                assert (r,e,net)==(expected['r'],expected['e'],expected['net'])
                w = realized(z,pos,u)
                row = rows[name,arm]
                assert w==tuple(int(row[t]) for t in ('first_width','first_net','first_harm','first_unsafe'))
                for x in ('r','e','net'):
                    checkclose(expected[x]/D,float(row[x]))
                profile[name][arm] = dict(r=r,e=e,net=net,first=w)
                if arm=='exact':
                    qualifies &= 2*r>=D and 20*e<=r
            effect = profile[name]['exact']['net']-profile[name]['scalar']['net']
            assert effect==uplift(z)
            contrast += effect
            models[name] = rank
            resampled[name] = []
            short[name] = 0
            assert len(prior[name])==B
        one,two = models.values()
        assert np.array_equal(one.group,two.group)
        for draw,co in enumerate(masses(one.G,151090+idx,B)):
            for name,rank in models.items():
                _,ids = rank.rank(co)
                short[name] += int(len(ids)<A)
                diff = uplift(rank.marks(ids))
                assert diff/D==prior[name][draw], (name,draw,diff/D,prior[name][draw])
                resampled[name].append(diff)
        print(corpus,B,'shared article resamples verified',flush=True)
    assert short==audit['short']
    assert qualifies==audit['conditions']
    checkclose(contrast/(4*D),audit['difference'])
    means = [sum(draw) for draw in zip(*resampled.values(),strict=True)]
    assert len(means)==B and len(profile)==4
    qs = interval(means,4*D)
    for new,old in zip(qs,audit['paired_percentile'],strict=True):
        checkclose(new,old)
    for name,draws in resampled.items():
        for new,old in zip(interval(draws,D),audit['intervals'][name],strict=True):
            checkclose(new,old)
    assert sum(y>0 for y in means)==audit['positive']
    assert (qualifies and qs[0]>0)==audit['passes']
    out = dict(inputs=sources,D=D,counts=profile,difference=contrast/(4*D),draws_checked=B*4,
               short=short,paired_percentile=qs,positive=sum(y>0 for y in means),
               conditions=qualifies,passes=qualifies and qs[0]>0)
    (HERE/'fresh_verified.json').write_text(json.dumps(out,indent=2)+'\n',encoding='utf8',newline='\n')
    print('Every profile, effect, bootstrap difference and decision verified.',qs)


if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Use Python with assertions enabled')
    arg = argparse.ArgumentParser()
    arg.add_argument('--run',action='store_true',help='read the fully revealed study files')
    arg.add_argument('--directory',type=Path,default=HERE.parent/'fresh'/'results')
    opt = arg.parse_args()
    self_test()
    if opt.run:
        run(opt.directory)
