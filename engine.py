import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error
CHANNELS=['Search','Social','Video','Display']
DECAY=np.array([.25,.4,.6,.3]); SCALE=np.array([9000,12000,15000,7000])
def transform(spend):
    a=np.zeros_like(spend,dtype=float)
    for i in range(len(spend)): a[i]=spend[i]+(DECAY*a[i-1] if i else 0)
    return 1-np.exp(-a/SCALE)
def sample():
    rng=np.random.default_rng(42); n=156; t=np.arange(n)
    spend=rng.uniform(2000,14000,(n,4)); season=np.sin(2*np.pi*t/52); promo=rng.binomial(1,.15,n)
    leads=120+transform(spend)@np.array([180,150,240,70])+25*season+45*promo+rng.normal(0,12,n)
    return pd.DataFrame({'week':pd.date_range('2023-01-02',periods=n,freq='W-MON'),**dict(zip(CHANNELS,spend.T)),'season':season,'promotion':promo,'leads':leads})
def fit(df):
    x=np.column_stack([transform(df[CHANNELS].to_numpy()),df[['season','promotion']]])
    y=df.leads.to_numpy(); cut=int(len(y)*.8)
    model=LinearRegression(positive=True).fit(x[:cut],y[:cut]); pred=model.predict(x[cut:]); return model,{'R2':r2_score(y[cut:],pred),'MAE':mean_absolute_error(y[cut:],pred)}
def response(budget,model): return (1-np.exp(-np.asarray(budget)/(1-DECAY)/SCALE))*model.coef_[:4]
def optimize(base,model,total):
    base=np.asarray(base); start=base/base.sum()*total
    result=minimize(lambda b:-response(b,model).sum(),start,method='SLSQP',bounds=[(.5*v,1.5*v) for v in start],constraints=[{'type':'eq','fun':lambda b:b.sum()-total}],options={'ftol':1e-10,'maxiter':1000})
    if not result.success: raise RuntimeError(result.message)
    return start,result.x
if __name__=='__main__':
    df=sample(); df.to_csv('sample_data.csv',index=False); m,metrics=fit(df); base,opt=optimize(df[CHANNELS].mean(),m,df[CHANNELS].mean().sum()); print(metrics); print(pd.DataFrame({'channel':CHANNELS,'baseline':base,'optimized':opt})); print('Projected media leads uplift:',response(opt,m).sum()/response(base,m).sum()-1)
