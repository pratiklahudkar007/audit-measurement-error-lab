"""Synthetic errors-in-variables audit analysis; no external data."""
import numpy as np
import json
from pathlib import Path
REGIMES=('classical','target_noise_shift','outcome_dependent','biased_reference')
BETA=1.5

def generate(seed,regime,n_validation=450,n_analysis=1800):
    if regime not in REGIMES or min(n_validation,n_analysis)<20:raise ValueError('Invalid scenario or sample size')
    rng=np.random.default_rng(seed)
    def cohort(n,target):
        g=rng.binomial(1,.35,n)
        x=rng.normal(0,1,n)+.65*g
        eps=rng.normal(0,1,n)
        y=2+BETA*x+.8*g+eps
        sd=1.65 if regime=='target_noise_shift' and target else .85
        w=x+rng.normal(0,sd,n)
        if regime=='outcome_dependent':w=w+.85*eps
        ref=x if regime!='biased_reference' else .70*x+.35*g+rng.normal(0,.25,n)
        return dict(g=g,x=x,y=y,w=w,ref=ref)
    v,a=cohort(n_validation,False),cohort(n_analysis,True)
    return v,a

def design(w,g):
    return np.column_stack((np.ones(len(w)),w,g))

def fit(y,w,g):
    X=design(w,g)
    if np.linalg.matrix_rank(X)<3:raise ValueError('Regression design is singular')
    return np.linalg.lstsq(X,y,rcond=None)[0]

def calc(v,a):
    # Only W, group and reference observed in calibration; W, group, Y in analysis.
    cc=fit(v['ref'],v['w'],v['g'])
    prediction=design(a['w'],a['g'])@cc
    if abs(cc[1])<1e-8:raise ValueError('Calibration slope too small')
    return dict(naive=float(fit(a['y'],a['w'],a['g'])[1]),corrected=float(fit(a['y'],prediction,a['g'])[1]),
                oracle=float(fit(a['y'],a['x'],a['g'])[1]),calibration_slope=float(cc[1]))

def diagnostics(v,a,est):
    fitted=design(v['w'],v['g'])@fit(v['ref'],v['w'],v['g'])
    ss=float(np.sum((v['ref']-np.mean(v['ref']))**2))
    r2=1-float(np.sum((v['ref']-fitted)**2))/ss if ss else None
    groups=[]
    for g in (0,1):
        vm=v['g']==g;am=a['g']==g
        rv=float(np.std(v['w'][vm],ddof=1));ra=float(np.std(a['w'][am],ddof=1))
        ratio=ra/rv if rv else None
        groups.append(dict(segment='Complex' if g else 'Routine',validation_n=int(vm.sum()),analysis_n=int(am.sum()),
            validation_w_sd=rv,analysis_w_sd=ra,sd_ratio=ratio,
            validation_ref_mean=float(v['ref'][vm].mean()),analysis_w_mean=float(a['w'][am].mean())))
    flags=[]
    if abs(est['calibration_slope'])<.2:flags.append('Weak calibration slope')
    if r2 is None or r2<.2:flags.append('Low calibration fit')
    if any(x['sd_ratio'] is None or not .8<=x['sd_ratio']<=1.25 for x in groups):flags.append('Measured exposure spread differs across cohorts')
    return dict(calibration_r2=r2,groups=groups,flags=flags,status='HOLD: transport or calibration warning' if flags else 'NO OBSERVED WARNING — assumptions still unverified')

def bootstrap(v,a,seed,repeats=120):
    rng=np.random.default_rng(seed)
    nv=len(v['w']);na=len(a['w']);values=[]
    for _ in range(repeats):
        iv=rng.integers(0,nv,nv);ia=rng.integers(0,na,na)
        vv={k:x[iv] for k,x in v.items()};aa={k:x[ia] for k,x in a.items()}
        try:values.append(calc(vv,aa))
        except ValueError:continue
    if len(values)<max(20,int(.9*repeats)):return None
    return {k:[float(x) for x in np.quantile([r[k] for r in values],[.025,.975])] for k in ['naive','corrected','oracle']}|{'successful':len(values),'requested':repeats}

def evaluate(seed,regime,with_bootstrap=False,rows=False,repeats=120):
    v,a=generate(seed,regime)
    est=calc(v,a);d=diagnostics(v,a,est)
    result=dict(seed=seed,regime=regime,validation_n=len(v['w']),analysis_n=len(a['w']),truth=BETA,estimates=est,diagnostics=d)
    if with_bootstrap:result['intervals']=bootstrap(v,a,seed+1000000,repeats)
    if rows:
        result['validation_rows']=[dict(case=f'V{i+1:04d}',segment=int(v['g'][i]),proxy=float(v['w'][i]),reference=float(v['ref'][i])) for i in range(len(v['w']))]
        result['analysis_rows']=[dict(case=f'A{i+1:04d}',segment=int(a['g'][i]),proxy=float(a['w'][i]),outcome=float(a['y'][i])) for i in range(len(a['w']))]
    return result

def benchmark(seeds=60):
    groups=[]
    for regime in REGIMES:
        results=[evaluate(s+1200,regime,True,repeats=120) for s in range(seeds)]
        out=dict(regime=regime,repeats=seeds,warning_count=sum(bool(r['diagnostics']['flags']) for r in results),
                 mean_calibration_slope=float(np.mean([r['estimates']['calibration_slope'] for r in results])),
                 mean_calibration_r2=float(np.mean([r['diagnostics']['calibration_r2'] for r in results])))
        for k in ('naive','corrected','oracle'):
            x=np.array([r['estimates'][k] for r in results]);intervals=[r['intervals'][k] for r in results if r['intervals']]
            out[k]=dict(mean=float(x.mean()),bias=float(x.mean()-BETA),rmse=float(np.sqrt(np.mean((x-BETA)**2))),
                        interval_runs=len(intervals),coverage=float(np.mean([lo<=BETA<=hi for lo,hi in intervals])) if intervals else None,
                        mean_width=float(np.mean([hi-lo for lo,hi in intervals])) if intervals else None)
        groups.append(out)
    return dict(seeds=seeds,n_validation=450,n_analysis=1800,rows=seeds*len(REGIMES)*2250,bootstrap_per_run=120,truth=BETA,groups=groups)
if __name__=='__main__':
    Path(__file__).with_name('benchmark.json').write_text(json.dumps(benchmark(),indent=2)+'\n')
