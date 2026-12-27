"""Rational global upper and lower bounds. No solver or experiment code needed.

Imports only the prior independent standard-library verification routines.
Run with python -B envelope_check.py from any directory.
"""
from verify import DEN, A, a, G, F, direct, support, values, weights, files, read, ROOT
from math import comb
import json

def replay():
    doc=read("envelope.json")
    old=read("joint50.json")
    train=list(read("training.json")["seq"].values())
    assert len(train)==6
    rho=F(doc["rho"])
    assert rho==F(1,2) and F(doc["gamma"])==G==F(1,20)
    # Regenerate the full feasible grid without grid.json or global_search.py.
    grid={(L,u) for L in range(a) for u in range(1,a-L+1) if 20*direct(L,u)<=DEN}
    assert len(grid)==204==doc["eligible"]
    v={k:F(sum(values(z)[k][2] for z in train),6*DEN) for k in grid}
    r={k:F(sum(values(z)[k][0] for z in train),6*DEN) for k in grid}
    # For all gains, E=0, R=1 in every column. The support inequality
    # therefore enforces lambda >= -rho*gamma/(1-rho), here -1/20.
    assert all(values("+"*A)[k][:2]==(DEN,0) for k in grid)
    lmin=-rho*G/(1-rho)
    def feasible(row):
        w=weights(row)
        t=F(row["slope"])
        assert F(row["rho"])==rho and lmin<=t<=G
        assert set(w)<=grid and len(w)==len(row["mix"])
        y=sum(w[k]*v[k] for k in w)
        rel=sum(w[k]*r[k] for k in w)
        assert y==F(row["train_mean_frac"]) and rel==F(row["train_release_frac"])>=rho
        # A full forward dynamic program independent of any interval dual.
        s=support(w,t)
        assert s==F(row["support"])<=rho*(G-t)==F(row["support_limit"])
        z=row["worst_history"]
        assert s==sum(w[k]*(values(z)[k][1]-t*values(z)[k][0]) for k in w)/DEN
        return y
    prior=feasible(old)
    lower=feasible(doc)
    assert prior==F(doc["original"])<=lower
    cursor=lmin
    upper=lower
    for part in doc["intervals"]:
        lo,hi=F(part["lo"]),F(part["hi"])
        assert lo==cursor<hi<=G
        cursor=hi
        dual={z:F(x) for z,x in part["dual"].items()}
        assert dual and min(dual.values())>=0
        # Sum the nonnegative prices *before* taking the worse endpoint.
        # This bound stays affine in lambda for each gate. Training-release
        # constraints are unnecessary for these dual witnesses.
        majorants=[]
        for k in grid:
            error=sum(x*F(values(z)[k][1],DEN) for z,x in dual.items())
            release=sum(x*F(values(z)[k][0],DEN) for z,x in dual.items())
            c=v[k]-error+G*rho*sum(dual.values())
            slope=release-rho*sum(dual.values())
            majorants.append(max(c+lo*slope,c+hi*slope))
        assert max(majorants)==F(part["upper"])
        upper=max(upper,max(majorants))
    assert cursor==G and upper==F(doc["upper"])
    assert upper-prior==F(doc["original_gap"])<F(169359,10**8)
    assert 0<=upper-lower==F(doc["gap"])<F(2,10**26)
    # Export exact results and a rounded-outwards decimal interval.
    scale=10**28
    def decimal(c):
        return f"{c//scale}.{c%scale:028d}"
    result=dict(sha256=files,eligible=len(grid),states=comb(A+3,3),
                intervals=len(doc["intervals"]),original=str(prior),
                lower=str(lower),upper=str(upper),gap=str(upper-lower),
                original_gap=str(upper-prior),original_gap_float=float(upper-prior),
                outward=[decimal(lower*scale//1),decimal(-((-upper)*scale//1))])
    return result

if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    out=replay()
    print("Training optimum in",out["outward"],"original maximum gain",out["original_gap_float"])
    (ROOT/"envelope_verified.json").write_text(json.dumps(out,indent=1)+"\n",encoding="utf8",newline="\n")
