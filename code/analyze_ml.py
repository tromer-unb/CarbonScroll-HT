#!/usr/bin/env python3
"""Grouped, fixed-hyperparameter RACE surrogate benchmark; all OOF predictions."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import json, time, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.feature_selection import f_regression, f_classif
from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier,ExtraTreesRegressor,ExtraTreesClassifier
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score,average_precision_score,roc_auc_score,balanced_accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBRegressor,XGBClassifier,DMatrix
import joblib
R=Path(__file__).resolve().parents[1]; O=R/'outputs'; O.mkdir(exist_ok=True); M=R/'models'; M.mkdir(exist_ok=True)
d=pd.read_csv(R/'data/manifest_R6_paired_k256.csv').sort_values('id').reset_index(drop=True)
assert len(d)==2464 and d.CIF.nunique()==1232 and d.groupby('CIF').size().eq(2).all()
features=[c for c in d if c.startswith(('race_rdf_','race_adf_','race_joint_'))]
assert len(features)==576
X=d[features].to_numpy(float); assert np.isfinite(X).all()
g=d.huckell_k256_sampled_gap_eV.to_numpy(); signed=d.huckell_k256_sampled_indirect_gap_signed_eV.to_numpy()
y={'energy':d.mace_energy_per_atom_eV.to_numpy(), 'signed_gap':signed, 'gap_class':(g>0.05).astype(int)}
groups=d.CIF.to_numpy(); folds=np.full(len(d),-1)
splits=list(StratifiedGroupKFold(5,shuffle=True,random_state=2026).split(X,y['gap_class'],groups))
for f,(tr,te) in enumerate(splits):
 assert not set(groups[tr])&set(groups[te]); folds[te]=f
assert (folds>=0).all()
names=['CART','RF','ExtraTrees','XGBoost']
def model(n,cls):
 if cls:
  return {'CART':lambda:DecisionTreeClassifier(max_depth=9,min_samples_leaf=5,random_state=2026),
   'RF':lambda:RandomForestClassifier(n_estimators=128,max_features='sqrt',min_samples_leaf=3,n_jobs=4,random_state=2026),
   'ExtraTrees':lambda:ExtraTreesClassifier(n_estimators=128,max_features='sqrt',min_samples_leaf=3,n_jobs=4,random_state=2026),
   'XGBoost':lambda:XGBClassifier(n_estimators=180,max_depth=4,learning_rate=.05,subsample=.85,colsample_bytree=.8,n_jobs=4,random_state=2026,eval_metric='logloss',tree_method='hist')}[n]()
 return {'CART':lambda:DecisionTreeRegressor(max_depth=9,min_samples_leaf=5,random_state=2026),
   'RF':lambda:RandomForestRegressor(n_estimators=128,max_features=.5,min_samples_leaf=3,n_jobs=4,random_state=2026),
   'ExtraTrees':lambda:ExtraTreesRegressor(n_estimators=128,max_features=.5,min_samples_leaf=3,n_jobs=4,random_state=2026),
   'XGBoost':lambda:XGBRegressor(n_estimators=180,max_depth=4,learning_rate=.05,subsample=.85,colsample_bytree=.8,n_jobs=4,random_state=2026,tree_method='hist')}[n]()
def select(tr,yy,cls,allowed):
 v=X[tr][:,allowed]; valid=np.std(v,axis=0)>1e-12; allowed=np.asarray(allowed)[valid]
 v=X[tr][:,allowed]
 with warnings.catch_warnings():
  warnings.simplefilter('ignore')
  score=(f_classif if cls else f_regression)(v,yy[tr])[0]
 return allowed[np.argsort(-np.nan_to_num(score,nan=-np.inf),kind='stable')[:64]]
def metrics(yy,p,cls):
 if cls:return {'AP':average_precision_score(yy,p),'ROC_AUC':roc_auc_score(yy,p),'balanced_accuracy':balanced_accuracy_score(yy,p>=.5)}
 return {'MAE':mean_absolute_error(yy,p),'RMSE':mean_squared_error(yy,p)**.5,'R2':r2_score(yy,p)}
pred=d[['id','CIF','axis','natoms']].copy(); pred['fold']=folds
stats=[]; audit=[]; shaparrays={}
for tar,yy in y.items():
 cls=tar=='gap_class'; pred[tar+'_true']=yy
 for name in ['Dummy']+names+['XGB_RDF_ADF']:
  pp=np.zeros(len(yy)); shapmat=np.zeros((len(yy),len(features)),dtype=np.float32); base=np.zeros(len(yy))
  for f,(tr,te) in enumerate(splits):
   now=time.monotonic()
   if name=='Dummy':
    pp[te]=yy[tr].mean() if cls else np.median(yy[tr])
   else:
    allowed=np.arange(64) if name=='XGB_RDF_ADF' else np.arange(len(features))
    # Select by name explicitly rather than relying on column order.
    if name=='XGB_RDF_ADF':allowed=np.array([j for j,c in enumerate(features) if 'joint' not in c])
    ss=select(tr,yy,cls,allowed)
    m=model('XGBoost' if name=='XGB_RDF_ADF' else name,cls)
    w=compute_sample_weight('balanced',yy[tr]) if cls else None
    m.fit(X[tr][:,ss],yy[tr],sample_weight=w)
    pp[te]=m.predict_proba(X[te][:,ss])[:,1] if cls else m.predict(X[te][:,ss])
    audit.extend({'target':tar,'model':name,'fold':f,'rank':j+1,'feature':features[i]} for j,i in enumerate(ss))
    if name=='XGBoost':
     # XGBoost's native exact TreeSHAP. Regression explained in physical units;
     # classification in raw log-odds, not calibrated probability.
     z=m.get_booster().predict(DMatrix(X[te][:,ss]),pred_contribs=True)
     raw=m.get_booster().predict(DMatrix(X[te][:,ss]),output_margin=True)
     np.testing.assert_allclose(z.sum(axis=1),raw,atol=2e-4,rtol=2e-5)
     shapmat[np.ix_(te,ss)]=z[:,:-1]; base[te]=z[:,-1]
   mm=metrics(yy[te],pp[te],cls)
   stats.append(dict(target=tar,model=name,fold=f,**mm))
   print(tar,name,f,mm,'sec',round(time.monotonic()-now,2),flush=True)
  pred[tar+'_'+name]=pp
  stats.append(dict(target=tar,model=name,fold='pooled',**metrics(yy,pp,cls)))
  if name=='XGBoost':
   shaparrays[tar]=shapmat; shaparrays[tar+'_base']=base
  if name in names:
   ss=select(np.arange(len(yy)),yy,cls,np.arange(len(features)))
   m=model(name,cls); m.fit(X[:,ss],yy,sample_weight=compute_sample_weight('balanced',yy) if cls else None)
   joblib.dump(dict(model=m,features=[features[i] for i in ss],target=tar,threshold_eV=.05),M/f'{tar}_{name}.joblib',compress=3)
  pd.DataFrame(stats).to_csv(O/'ml_metrics.csv',index=False)
  pred.to_csv(O/'ml_oof_predictions.csv',index=False)
  pd.DataFrame(audit).to_csv(O/'ml_selected_features.csv',index=False)
  if shaparrays:np.savez_compressed(O/'tree_shap_oof.npz',ids=d.id.to_numpy(),features=features,**shaparrays)
# paired direction predictions; model selection not implied by exploratory OOF summaries.
p=pred.pivot(index='CIF',columns='axis')
res=[]
for n in names:
 a=p['energy_true']['a']-p['energy_true']['b']; b=p['energy_'+n]['a']-p['energy_'+n]['b']
 res.append(dict(model=n,MAE_meV_atom=mean_absolute_error(a,b)*1000,sign_agreement_gt_5meV=float(np.mean(np.sign(a[abs(a)>.005])==np.sign(b[abs(a)>.005])))))
pd.DataFrame(res).to_csv(O/'ml_paired_metrics.csv',index=False)
print('COMPLETE',flush=True)
