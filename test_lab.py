import unittest,csv,io
import numpy as np
from measurement import generate,calc,fit,bootstrap,diagnostics,evaluate,benchmark,BETA
from fastapi.testclient import TestClient
from app import app
class TestCore(unittest.TestCase):
    def test_design(self):
        w=np.array([1,2,3,4,5,6]);g=np.array([0,1,0,1,0,1]);np.testing.assert_allclose(fit(2+3*w+4*g,w,g),[2,3,4])
    def test_singular(self):
        with self.assertRaises(ValueError):fit(np.arange(8),np.ones(8),np.zeros(8))
    def test_bad_regime(self):
        with self.assertRaises(ValueError):generate(1,'bad')
    def test_size(self):
        v,a=generate(1,'classical');self.assertEqual(len(v['w']),450);self.assertEqual(len(a['w']),1800)
    def test_independent_cohorts(self):
        v,a=generate(1,'classical');self.assertFalse(np.array_equal(v['x'],a['x'][:450]))
    def test_reproduce(self):self.assertEqual(evaluate(1200,'classical'),evaluate(1200,'classical'))
    def test_oracle(self):self.assertAlmostEqual(evaluate(1200,'classical')['estimates']['oracle'],1.5,delta=.1)
    def test_classic(self):
        r=evaluate(1200,'classical');e=r['estimates'];self.assertLess(abs(e['corrected']-BETA),abs(e['naive']-BETA))
    def test_algebra(self):
        v,a=generate(1200,'classical');r=calc(v,a);self.assertAlmostEqual(r['naive']/r['calibration_slope'],r['corrected'])
    def test_shift(self):
        a=evaluate(1200,'classical');b=evaluate(1200,'target_noise_shift')
        self.assertEqual(a['estimates']['calibration_slope'],b['estimates']['calibration_slope'])
        self.assertTrue(b['diagnostics']['flags']);self.assertLess(b['estimates']['corrected'],1.0)
    def test_differential(self):
        r=evaluate(1200,'outcome_dependent');self.assertGreater(r['estimates']['corrected'],2);self.assertFalse(r['diagnostics']['flags'])
    def test_reference_bias(self):
        r=evaluate(1200,'biased_reference');self.assertGreater(r['estimates']['corrected'],1.75);self.assertFalse(r['diagnostics']['flags'])
    def test_bootstrap(self):
        v,a=generate(1200,'classical');r=bootstrap(v,a,98,30);self.assertEqual(r,bootstrap(v,a,98,30));self.assertEqual(r['successful'],30)
        for k in ('naive','corrected','oracle'):self.assertLess(r[k][0],r[k][1])
    def test_no_reference_leak(self):
        r=evaluate(1200,'classical',rows=True);self.assertNotIn('outcome',r['validation_rows'][0]);self.assertNotIn('reference',r['analysis_rows'][0]);self.assertNotIn('x',r['analysis_rows'][0])
    def test_diagnostic_counts(self):
        r=evaluate(1200,'classical');self.assertEqual(sum(g['validation_n'] for g in r['diagnostics']['groups']),450)
    def test_benchmark(self):
        b=benchmark(2);self.assertEqual(b['rows'],18000);self.assertEqual(len(b['groups']),4)
        self.assertLess(b['groups'][0]['corrected']['rmse'],b['groups'][0]['naive']['rmse'])
class TestAPI(unittest.TestCase):
    c=TestClient(app)
    def test_home(self):self.assertIn('Bad measurements',self.c.get('/').text)
    def test_static(self):
        for path in ['/style.css','/ui.js','/docs']:self.assertEqual(self.c.get(path).status_code,200)
    def test_validation(self):
        for q in ['regime=nope','cohort=nope','seed=-1','page=0','limit=101']:self.assertEqual(self.c.get('/api/audit?'+q).status_code,422)
    def test_page(self):
        a=self.c.get('/api/audit?limit=10').json();b=self.c.get('/api/audit?limit=10&page=2').json()
        self.assertEqual(a['estimates'],b['estimates']);self.assertNotEqual(a['rows'][0]['case'],b['rows'][0]['case'])
    def test_analysis(self):
        r=self.c.get('/api/audit?cohort=analysis').json();self.assertEqual(r['total'],1800);self.assertIn('outcome',r['rows'][0])
    def test_export(self):
        for c,n in [('analysis',1800),('validation',450)]:
            rows=list(csv.DictReader(io.StringIO(self.c.get('/api/export?cohort='+c).text)))
            self.assertEqual(len(rows),n);self.assertNotIn('x',rows[0])
    def test_bench(self):self.assertEqual(self.c.get('/api/benchmark').json()['rows'],540000)
if __name__=='__main__':unittest.main()
