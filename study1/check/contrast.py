"""Exact minimum signed net difference over every ternary history.

The two rectangles see the same audit and differ only in the gain threshold.
The recurrence counts all audit masks that change the paired running payoff
on adding one arbitrary symbol. There is no truncation in the harm count.
"""
from fractions import Fraction
from functools import lru_cache
from itertools import product, combinations
import json
from math import comb
from pathlib import Path

from verify_vertices import score


def worst(A,a,L,u,v,m):
    assert 1<=u<v<=a-L and 0<=m<=A-a
    C = tuple(tuple(comb(n,k) for k in range(a+1)) for n in range(A+1))

    @lru_cache(None)
    def split(j,nt,gh,audited):
        """Multiplicity on ties of the previous prefix and arbitrary suffix.

        Return numbers with previous coverage >=m and exactly m-1.
        j previous, nt previous nonzero signs, gh previous audited nonzero.
        """
        t = j-nt
        s = A-j-1
        k = a-gh-audited
        if not 0<=k<=s+t:
            return 0,0
        r = j-m-gh
        if r>=min(k,t):
            return C[t+s][k],0
        first = max(0,k-s)
        covered = sum(C[t][i]*C[s][k-i] for i in range(first,r+1))
        entry = C[t][r+1]*C[s][k-r-1] if r+1>=first else 0
        return covered,entry

    @lru_cache(None)
    def increments(j,p,d):
        """Three action coefficients at a prefix containing p gains and d harms.

        Until the (L+1)st sampled harm, the gap equals the current unreviewed
        net when g in [u,v) and coverage >=m, zero otherwise. Subsequently
        this gap never changes. Sum the incremental changes over masks.
        """
        if j < m+u-1 or p < u-1:
            return 0,0,0
        slope = intercept = enter = 0
        for h in range(min(L,d)+1):
            H = C[d][h]
            # The new item is unreviewed. At the first covered index,
            # the entire previous net enters, plus the new sign.
            for g in range(u,v):
                if p<g:
                    break
                w = C[p][g] * H
                covered,entry = split(j,p+d,g+h,0)
                slope += w*(covered+entry)
                intercept += w*entry*(p-g-d+h)
            # The new item is a reviewed gain. It does not change the net
            # directly but can switch a previously covered index in or out.
            for g,sign in ((u-1,1),(v-1,-1)):
                if p>=g:
                    covered,_ = split(j,p+d,g+h,1)
                    enter += sign*H*C[p][g]*covered*(p-g-d+h)
        return intercept-slope,intercept,intercept+slope+enter

    # Suffix optimization over every feasible (prefix length, harms, gains).
    # After j>=m+a the coverage must be met regardless of the tie count, so
    # use the same already-covered multiplicities for any j>=m+a with p+d fixed.
    V = [[0]*(A-d+1) for d in range(A+1)]
    back = []
    for j in range(A-1,-1,-1):
        W = []
        choices = []
        for d in range(j+1):
            w = []
            b = bytearray()
            for p in range(j-d+1):
                j0 = max(p+d,min(j,m+a))
                minus,zero,plus = increments(j0,p,d)
                options = (minus+V[d+1][p], zero+V[d][p], plus+V[d][p+1])
                val = min(options)
                w.append(val)
                b.append(options.index(val))
            W.append(w)
            choices.append(b)
        V = W
        back.append(choices)
    p = d = 0
    z = ''
    for decisions in reversed(back):
        symbol = '-0+'[decisions[d][p]]
        z += symbol
        p += symbol=='+'
        d += symbol=='-'
    split.cache_clear()
    increments.cache_clear()
    return V[0][0],z


def literal(z,a,L,u,v,m):
    out = 0
    for J in combinations(range(len(z)),a):
        def net(threshold):
            for j in range(len(z),0,-1):
                done = ''.join(z[i] for i in J if i<j)
                pending = ''.join(z[i] for i in range(j) if i not in J)
                if done.count('+')>=threshold and done.count('-')<=L and len(pending)>=m:
                    return pending.count('+')-pending.count('-')
            return 0
        out += net(u)-net(v)
    return out


def self_test():
    cases = [(4,2,0,1,2,0),(5,3,1,1,2,2),(6,4,1,1,3,1),
             (7,3,0,1,3,3),(7,4,1,2,3,2),(7,5,2,1,3,2)]
    for A,*theta in cases:
        val,z = worst(A,*theta)
        assert literal(z,*theta)==val
        assert val==min(literal(h,*theta) for h in product('+-0',repeat=A))
    return len(cases)


def main():
    if not __debug__:
        raise RuntimeError('Assertions required')
    ntest = self_test()
    A,a,L,u,v,q,m = 130,53,3,14,16,15,20
    val,z = worst(A,a,L,u,v,m)
    low = score(z,A,a,L,u,q,m)
    high = score(z,A,a,L,v,q,m)
    assert low[2]-high[2]==val
    den = comb(A,a)
    note = dict(A=A,a=a,L=L,u_low=u,u_high=v,q=q,m=m,
                brute_designs=ntest,states=comb(A+3,3),
                numerator=val,denominator=den,exact=str(Fraction(val,den)),
                expected=val/den,history=z,harms=z.count('-'),gains=z.count('+'),
                ties=z.count('0'),columns=['r','e','net'],counts14=low,counts16=high)
    print(note)
    Path(__file__).with_suffix('.json').write_text(json.dumps(note,indent=2)+'\n',
                                                   encoding='utf8',newline='\n')


if __name__=='__main__':
    main()
