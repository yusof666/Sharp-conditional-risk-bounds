"""Sensitivity to rank corruption without changing labels. See stress_plan.md."""
from replay import *
def generate():
    import form
    from scipy.special import softmax
    scores,blocks,_,_=form.material()
    pos=0;random_tail=[];rng=np.random.default_rng(262702)
    for order,n in [(form.ORDER[:7],38),(form.ORDER[7:],22)]:
        groups=[]
        for d,c in order:
            data=sorted((g['day'],g['group'],i) for i,g in enumerate(map(json.loads,form.gzip.open(Path('..',d,'data',c+'.jsonl.gz')))))
            groups.extend((c,i) for _,_,i in data)
        for subset in np.array_split(np.arange(len(groups)),n):
            b=blocks[pos];pos+=1
            full=[(c,k) for ix in subset for c,i in [groups[ix]] for k in range(i*24,i*24+24)
                  if scores[c][0][k]!=scores[c][1][k]]
            tail=[pair for pair in full if pair not in set(b['top'])]
            assert len(full)==b['candidates'] and len(tail)+130==len(full)
            picks=[tail[j] for j in rng.permutation(len(tail))[:130]]
            assert len(picks)==len(set(picks))==130 and not set(picks).intersection(b['top'])
            random_tail.append(dict(top=picks))
    permutation=rng.permutation(60).tolist()
    convert=lambda rows:[''.join('0+-'[v] for v in x) for x in form.masked(scores,rows,range(60),False).values()]
    base=convert(blocks);low=convert(random_tail)
    assert base==[x['z'] for x in load(R/'histories.json')['lists']]
    form.freeze(R/'perturb.json',dict(order=permutation,low=low,plan=sha(R/'stress_plan.md')))
def main():
    data=load(R/'perturb.json');low=data['low'];order=data['order']
    assert data['plan']==sha(R/'stress_plan.md') and sorted(order)==list(range(N))
    base=[x['z'] for x in load(R/'histories.json')['lists']]
    cases={}
    for pct in (0,25,50,75,100):
        k=(A*pct+50)//100
        cases['within_'+str(pct)]=[x[:A-k]+y[:k] for x,y in zip(base,low)]
    for m in (15,30,45):
        cases['between_'+str(m)]=[low[i] if i in order[:m] else base[i] for i in range(N)]
    cases['constructed']=['+'*A]*35+['0'*A]*25
    d=Design(A,a,3,14,15,20);trials=100000
    rng=np.random.default_rng(262703)
    ids=np.argsort(rng.random((trials,N)),axis=1).astype(np.int8)
    uniforms=rng.random((trials,30));rows=[]
    for case,z in cases.items():
        c=[history_score(d,x) for x in z]
        assert all(20*t['e']<=D for t in c)
        dyn=pilot_dp(c)
        r,e,net=[np.array([x[k]/D for x in c]) for k in ('r','e','net')]
        S=(uniforms<r[ids[:,:30]]).sum(1)
        t=ids[:,30:]
        rt,et,g=[u[t].mean(1) for u in (r,e,net)]
        bad=rt<=.5
        if case!='constructed':assert np.min(abs(rt-.5))>1e-12
        for s in (20,23):
            hit=S>=s;ex=exact_log(dyn,30,s)
            if case=='constructed' and s==20:
                truth=sum(comb(35,i)*comb(25,30-i) for i in range(20,31))/comb(60,30)
                assert truth==ex['prob_pass'] and np.all(bad|(~hit))
            assert abs(hit.mean()-ex['prob_pass'])<.008
            rows.append(dict(case=case,critical=s,full_R=r.mean(),full_E=e.mean(),
                full_conditional=e.sum()/r.sum() if r.sum() else None,full_net=net.mean(),
                **ex,trials=trials,pass_sim=int(hit.sum()),null=int(bad.sum()),false_cert=int((hit&bad).sum()),
                risk_fail=int((hit&(et>.05*rt)).sum()),negative_net=int((hit&(g<=0)).sum())))
        print(case,round(r.mean(),4),[(v['critical'],v['false_cert'],v['pass_sim']) for v in rows[-2:]],flush=True)
    table(O/'stress.csv',rows)
if __name__=='__main__':
    assert __debug__
    if '--form' in sys.argv:generate()
    main()
