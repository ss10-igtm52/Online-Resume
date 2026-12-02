import numpy as np,pandas as pd,json,sys
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,LinearRegression
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import roc_auc_score, f1_score,r2_score
from sklearn.ensemble import IsolationForest
from scipy.special import expit
from scipy.optimize import minimize_scalar
R=Path(__file__).parent; rng=np.random.default_rng(42); out={}
def save(name,df,results):
 p=R/'projects'/name;p.mkdir(exist_ok=True);df.to_csv(p/'synthetic.csv',index=False);(p/'results.json').write_text(json.dumps(results,indent=2));out[name]=results
# customer: independent probabilistic outcomes, held-out evaluation
n=3000; visits=rng.poisson(6,n); rec=rng.integers(1,180,n); orders=rng.poisson(4,n); spend=rng.gamma(3,45,n); X=pd.DataFrame(dict(visits=visits,recency=rec,orders=orders,spend=spend)); buy=rng.binomial(1,expit(-2+.25*visits-.012*rec+.15*orders)); churn=rng.binomial(1,expit(-1+.018*rec-.35*orders)); a,b=train_test_split(np.arange(n),test_size=.25,random_state=42); res={};df=X.copy()
for name,y in [('purchase',buy),('churn',churn)]:
 m=make_pipeline(StandardScaler(),LogisticRegression()).fit(X.iloc[a],y[a]);p=m.predict_proba(X)[:,1];df[name]=y;df[name+'_score']=p;res[name+'_auc']=round(roc_auc_score(y[b],p[b]),3)
k=make_pipeline(StandardScaler(),KMeans(n_clusters=4,random_state=42,n_init=10)).fit(X.iloc[a]);df['segment']=k.predict(X);df['value_proxy']=spend*orders*.3*(1-df.churn_score);res['segments']=df.groupby('segment').size().tolist();res['customers']=df[['purchase_score','churn_score','value_proxy']].round(4).to_dict('records');save('customer',df,res)
# social: held-out text templates, no external LLM
phrases={'positive':['love the smooth ride','excellent service','great value','very happy with quality','impressive performance','delighted with support'], 'negative':['hate the long wait','poor service','terrible value','disappointed with quality','unreliable performance','frustrated with support'], 'neutral':['asked about the ride','service appointment scheduled','checking the price','quality specifications listed','performance details requested','support hours listed']}; records=[]
for label,ps in phrases.items():
 for i,p in enumerate(ps):
  for j in range(35):records.append((f'{p} {rng.choice(["today","this week","online","at dealer"])}',label,i,rng.choice(['Atlas','Nova','Orion']),rng.choice(['service','product','price'])))
df=pd.DataFrame(records,columns=['text','sentiment','template','brand','topic']);train=df.template<4; m=make_pipeline(TfidfVectorizer(ngram_range=(1,2)),LogisticRegression()).fit(df.text[train],df.sentiment[train]);df['prediction']=m.predict(df.text);save('social',df,{'macro_f1':round(f1_score(df.sentiment[~train],df.prediction[~train],average='macro'),3),'counts':df.groupby(['brand','prediction']).size().unstack(fill_value=0).to_dict('index'),'vocabulary':{w: m[-1].coef_[:,i].round(5).tolist() for w,i in m[0].vocabulary_.items()},'idf':{w:round(float(m[0].idf_[i]),5) for w,i in m[0].vocabulary_.items()},'classes':m[-1].classes_.tolist(),'intercept':m[-1].intercept_.tolist()})
# growth: anomaly model trained on baseline, recent shift
n=120; clicks=rng.integers(850,1150,n); cost=clicks*rng.normal(1.5,.08,n); cost[-30:]*=1.25; orders=rng.binomial(clicks,.05); df=pd.DataFrame(dict(day=np.arange(1,n+1),clicks=clicks,spend=cost,orders=orders));df['cac']=cost/orders;df['cpc']=cost/clicks;df['cvr']=orders/clicks; cols=['cac','cpc','cvr'];m=IsolationForest(contamination=.05,random_state=42).fit(df[cols].iloc[:90]);df['anomaly']=m.predict(df[cols])==-1;save('growth',df,{'baseline':df.iloc[60:90][['spend','clicks','orders']].sum().to_dict(),'recent':df.iloc[90:][['spend','clicks','orders']].sum().to_dict(),'anomalies':int(df.anomaly.iloc[90:].sum()),'daily':df.cac.round(2).tolist()})
# pricing log demand, chronological holdout
price=rng.uniform(65,145,240); demand=np.exp(12-1.55*np.log(price)+rng.normal(0,.12,240));df=pd.DataFrame(dict(price=price,demand=demand));m=LinearRegression().fit(np.log(price[:180,None]),np.log(demand[:180]));e=float(m.coef_[0]);a=float(m.intercept_);save('pricing',df,{'elasticity':e,'intercept':a,'holdout_r2':r2_score(np.log(demand[180:]),m.predict(np.log(price[180:,None]))),'optimal_price':float(minimize_scalar(lambda p:-(p-40)*np.exp(a)*p**e,bounds=(65,145),method='bounded').x)})
# strategy: scenario simulation with common draws
n=4000;df=pd.DataFrame({'demand_multiplier':rng.lognormal(-.02,.22,n),'cost_multiplier':rng.lognormal(0,.12,n)});save('strategy',df,{'draws':df.round(5).to_numpy().tolist(),'markets':[{'name':'Market A','revenue':1.4,'cost':.85,'investment':1.5},{'name':'Market B','revenue':1.1,'cost':.6,'investment':1.2},{'name':'Market C','revenue':1.8,'cost':1.2,'investment':1.7}]})
sys.path.insert(0,str(R/'projects/media'));import engine
m,metrics=engine.fit(engine.sample());out['media']={'r2':metrics['R2'],'mae':metrics['MAE'],'coefficients':m.coef_[:4].tolist(),'decay':engine.DECAY.tolist(),'scale':engine.SCALE.tolist(),'baseline':engine.sample()[engine.CHANNELS].mean().tolist()};(R/'docs/data.js').write_text('window.DATA='+json.dumps(out)+';');print({k:{a:b for a,b in v.items() if isinstance(b,(int,float))} for k,v in out.items()})
