"""몬테카를로: RE+집락강건 SE의 95% CI 포함률 (합성 자료)."""
import numpy as np, pandas as pd
from panel_models import random_effects
rng=np.random.default_rng(7); hit={'reg1':0,'k_5_x_reg1':0}; R=300
for r in range(R):
    n=500; reg1=rng.binomial(1,.76,n); u=rng.normal(0,.2,n); rows=[]
    for i in range(n):
        for k in range(1,6):
            if rng.random()<.6: rows.append((i,k,reg1[i],5+(.2-.03*(k-1))*reg1[i]+.04*(k-1)+u[i]+rng.normal(0,.2)))
    d=pd.DataFrame(rows,columns=['pid','k','reg1','y'])
    kd=pd.get_dummies(d.k,prefix='k',drop_first=True).astype(float); inter=kd.mul(d.reg1,axis=0).add_suffix('_x_reg1')
    X=pd.concat([pd.Series(1.0,index=d.index,name='const'),d[['reg1']],kd,inter],axis=1); nm=list(X.columns)
    tv=[nm.index(c) for c in nm if c.startswith('k_')]
    t,_=random_effects(d.y.to_numpy(),X.to_numpy(),d.pid.to_numpy(),nm,tv)
    for c,tr in [('reg1',.2),('k_5_x_reg1',-.12)]:
        hit[c]+= t.loc[c,'CI하한']<=tr<=t.loc[c,'CI상한']
print({c:round(v/R,3) for c,v in hit.items()},'reps',R)
