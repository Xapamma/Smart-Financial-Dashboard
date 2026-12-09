import unittest
import numpy as np
import pandas as pd
from benchmark import votes,filter_sources,combine
class Checks(unittest.TestCase):
    def test_exact_match(self):
        p,q=votes(np.array([[0.,.4,.6]]),np.array([[0,1,2]]),np.array(['exact','other','other']),np.array([1.,1000.,1000.]),3)
        self.assertEqual(p.tolist(),['exact']);self.assertEqual(q[0],1.)
    def test_source_weight_changes_vote(self):
        a=(np.array([[.1,.2,.3]]),np.array([[0,1,2]]),np.array(['a','b','b']))
        self.assertEqual(votes(*a,np.ones(3),3)[0].tolist(),['a'])
        self.assertEqual(votes(*a,np.array([1.,20.,20.]),3)[0].tolist(),['b'])
    def test_k_limit(self):
        p,q=votes(np.array([[.1,.2,.3]]),np.array([[0,1,2]]),np.array(['a','b','b']),np.array([1.,20.,20.]),1)
        self.assertEqual(p.tolist(),['a']);self.assertEqual(q[0],1.)
    def test_family_isolation(self):
        s={'current':pd.DataFrame({'g':['store num x','store num y','different'],'family':['store','store','different']})}
        v=pd.DataFrame({'g':['store num x'],'family':['store']})
        self.assertEqual(filter_sources(s,v,True)['current'].g.tolist(),['different'])
        self.assertEqual(filter_sources(s,v,False)['current'].g.tolist(),['store num y','different'])
    def test_source_mass(self):
        _,w=combine(pd.DataFrame({'x':['r']*3}),{'current':pd.DataFrame({'x':['s']*20}),'mitul':pd.DataFrame({'x':['m']*7})})
        self.assertAlmostEqual(w[:3].sum(),w[3:].sum());self.assertAlmostEqual(w[3:23].sum(),w[23:].sum())
if __name__=='__main__':unittest.main()
