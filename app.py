from pathlib import Path
from typing import Literal
import csv,io,json
from fastapi import FastAPI,Query
from fastapi.responses import HTMLResponse,FileResponse,Response
from measurement import evaluate
ROOT=Path(__file__).resolve().parent
app=FastAPI(title='Audit Measurement Error Lab')
Regime=Literal['classical','target_noise_shift','outcome_dependent','biased_reference']
Cohort=Literal['validation','analysis']
@app.get('/',response_class=HTMLResponse)
def index():return (ROOT/'index.html').read_text()
@app.get('/style.css')
def css():return FileResponse(ROOT/'style.css',media_type='text/css')
@app.get('/ui.js')
def js():return FileResponse(ROOT/'ui.js',media_type='application/javascript')
@app.get('/api/benchmark')
def bench():return json.loads((ROOT/'benchmark.json').read_text())
@app.get('/api/audit')
def audit(seed:int=Query(1200,ge=0,le=999999),regime:Regime='classical',cohort:Cohort='validation',page:int=Query(1,ge=1),limit:int=Query(25,ge=1,le=100)):
    r=evaluate(seed,regime,with_bootstrap=True,rows=True)
    vals=r.pop('validation_rows');ana=r.pop('analysis_rows')
    items=vals if cohort=='validation' else ana
    r.update(cohort=cohort,total=len(items),page=page,limit=limit,rows=items[(page-1)*limit:page*limit]);return r
@app.get('/api/export')
def export(seed:int=Query(1200,ge=0,le=999999),regime:Regime='classical',cohort:Cohort='validation'):
    r=evaluate(seed,regime,rows=True);rows=r[cohort+'_rows'];s=io.StringIO();w=csv.DictWriter(s,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return Response(s.getvalue(),media_type='text/csv',headers={'Content-Disposition':f'attachment; filename="{cohort}_fictional.csv"'})
