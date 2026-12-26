"""ICRAgent adapted from the supplied round-robin kit; see agent.diff."""
import random
import numpy as np
from core import finite

class ICRAgent:
    def __init__(self, dim, n_actions, args):
        self.dim=dim; self.n_actions=n_actions; self.args=args
        self.s=np.empty((0,dim),np.float32)
        self.s2=np.empty((0,dim),np.float32)
        self.a=np.empty((0,),np.int64)
        self.r=np.empty((0,),np.float32)
        self.terminal=np.empty((0,),np.float32)
        self.eids=np.empty((0,),np.int64)
        self.hist={}; self.ep_id=0; self.model=None; self.fit_count=0
    def features(self, states, actions):
        states=np.asarray(states,dtype=np.float32).reshape(-1,self.dim)
        actions=np.asarray(actions,dtype=np.int64).reshape(-1)
        return np.concatenate((states,np.eye(self.n_actions,dtype=np.float32)[actions]),axis=1)
    def act(self, s, eps):
        if self.model is None or random.random()<eps: return random.randrange(self.n_actions)
        x=self.features(np.repeat(np.asarray(s,dtype=np.float32)[None,:],self.n_actions,axis=0),
                        np.arange(self.n_actions))
        q = finite(self.model.predict(x), 'policy Q')
        self.q_min = min(self.q_min, float(q.min()))
        self.q_max = max(self.q_max, float(q.max()))
        return int(np.argmax(q))
    def update(self, trajectory, episode_shaped_return):
        # Compare to returns of accepted episodes *currently* in context.
        if len(self.s) >= self.args.budget:
            return False
        if self.hist and not (episode_shaped_return > np.quantile(list(self.hist.values()), .95)):
            return False
        if not trajectory: return False
        ss,aa,rr,ss2,tt=zip(*trajectory)
        self.s=np.vstack((self.s,np.asarray(ss,np.float32)))
        self.a=np.r_[self.a,np.asarray(aa,np.int64)]
        self.r=np.r_[self.r,np.asarray(rr,np.float32)]
        self.s2=np.vstack((self.s2,np.asarray(ss2,np.float32)))
        self.terminal=np.r_[self.terminal,np.asarray(tt,np.float32)]
        eid=self.ep_id; self.ep_id+=1
        self.eids=np.r_[self.eids,np.full(len(trajectory),eid,np.int64)]
        self.hist[eid]=float(episode_shaped_return)
        self.fqi()
        return True
    def make_model(self,cached):
        from tabpfn import TabPFNRegressor
        return TabPFNRegressor(device=self.args.device, n_estimators=self.args.ensemble,
               model_path=str(self.args.checkpoint.resolve()), n_jobs=1,
               random_state=0,fit_mode='fit_with_cache' if cached else 'fit_preprocessors',
               ignore_pretraining_limits=True)
    def fqi(self):
        x=self.features(self.s,self.a)
        # Appendix B: uniform noise avoids std=0 on TabPFN target normalization
        rewards=self.r + np.random.uniform(0,1e-4,len(self.r)).astype(np.float32)
        nx=np.concatenate([self.features(self.s2,np.full(len(self.s2),a,dtype=np.int64))
                           for a in range(self.n_actions)],axis=0)
        model=self.make_model(self.args.iterations==0)
        model.fit(x,rewards); self.fit_count+=1
        for i in range(self.args.iterations):
            pred=finite(model.predict(nx), 'FQI Q').reshape(self.n_actions,-1).max(axis=0)
            y=rewards + .99*(1-self.terminal)*pred
            finite(y, 'FQI target')
            self.target_min = float(y.min())
            self.target_max = float(y.max())
            old=model
            model=self.make_model(i==self.args.iterations-1)
            model.fit(x,y); self.fit_count+=1
            del old
        self.model=model


