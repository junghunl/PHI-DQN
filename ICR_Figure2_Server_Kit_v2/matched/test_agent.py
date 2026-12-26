"""Direct tests of the kit-derived agent. Finite toy oracle exposes every FQI target."""
import unittest
from types import SimpleNamespace
import numpy as np
from agent import ICRAgent
from core import ENVS,epsilon,reward

class ToyModel:
    def __init__(self,store):
        self.store=store
    def fit(self,x,y):
        self.store.append(y.copy())
    def predict(self,x):
        return 5*x[:,0]+x[:,-1]

class ToyAgent(ICRAgent):
    def make_model(self,cached):
        return ToyModel(self.labels)

def agent():
    a=ToyAgent(1,2,SimpleNamespace(budget=3,iterations=10))
    a.labels=[]
    return a

class AgentTests(unittest.TestCase):
    def test_crossing_and_freeze(self):
        a=agent()
        traj=[([0],0,1,[2],0.),([1],1,2,[4],1.)]
        self.assertTrue(a.update(traj,3))
        self.assertFalse(a.update(traj,3))
        self.assertTrue(a.update(traj,4))
        self.assertEqual(len(a.s),4)
        self.assertFalse(a.update(traj,999))
        self.assertEqual(a.fit_count,22)
        self.assertEqual(list(a.hist.values()),[3,4])
    def test_batch_order_backup_and_termination(self):
        a=agent()
        a.update([([0],0,1,[2],0.),([1],1,2,[4],1.)],3)
        r=a.labels[0]
        self.assertEqual(len(a.labels),11)
        for y in a.labels[1:]:np.testing.assert_allclose(y,r+[.99*11,0],rtol=1e-6)
        np.testing.assert_array_equal(a.features([[2],[4]],[1,0]),[[2,0,1],[4,1,0]])
    def test_nan_q_rejected(self):
        a=agent()
        a.make_model=lambda cached: SimpleNamespace(fit=lambda x,y:None,predict=lambda x:np.full(len(x),np.nan))
        with self.assertRaises(FloatingPointError):a.update([([0],0,1,[0],0.)],1)
    def test_schedule_and_rewards(self):
        for e,base in zip(ENVS,[.95,.7,.7]):
            self.assertEqual([epsilon(e,1),epsilon(e,2),epsilon(e,10000)],[1,base,.1])
        self.assertAlmostEqual(reward(ENVS[0],[0,1,0,1,0,0]),1.)
        self.assertAlmostEqual(reward(ENVS[1],[2.4,0,np.pi/15,0]),0.)
        self.assertAlmostEqual(reward(ENVS[2],[-.3,-.02]),-.3)
if __name__=="__main__": unittest.main()
