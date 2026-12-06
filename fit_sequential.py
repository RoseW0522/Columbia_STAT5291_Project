"""Full-request staged OLS/Gamma models from the frozen RQ1 sufficient statistics.
Run: python fit_sequential.py INPUT_ROOT OUTPUT_ROOT
No fitting subsample is used. Existing endpoint fits are independently checked.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np,pandas as pd
from scipy import sparse,linalg,optimize,stats
from scipy.sparse.linalg import lsmr
sys.path.insert(0,str(Path(sys.argv[1])/'code'))
import run_analysis as original
source=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(exist_ok=True,parents=True)
gall=pd.read_csv(source/'data/analysis_sufficient_statistics.csv',float_precision='round_trip')
day=pd.read_csv(source/'data/calendar_sufficient_statistics.csv.gz',float_precision='round_trip')
boroughs=['Brooklyn','Manhattan','Queens','Staten Island']
summaries=[];effects=[];blocks=[];verification=[]
def gram(X,w):return (X.T@X.multiply(np.asarray(w)[:,None])).toarray()
def inverse(A):return linalg.cho_solve(linalg.cho_factor(A,lower=True),np.eye(len(A)))
def wald(beta,V,indices):
 b=beta[indices];v=V[np.ix_(indices,indices)];sc=np.sqrt(np.maximum(np.diag(v),0))
 if np.any(sc<=0):return None,0
 corr=v/sc[:,None]/sc[None,:];eig=np.linalg.eigvalsh((corr+corr.T)/2)
 rank=int(np.sum(eig>1e-9))
 if rank<len(indices):return None,rank
 return float(b@linalg.solve(v,b,assume_a='sym')),rank
for series,family,count,old0,old3 in [('ols_all','OLS','n_all','ols_unadjusted','ols_adjusted'),('ols_positive','OLS','n_positive','ols_positive_unadjusted','ols_positive_adjusted'),('gamma_positive','Gamma','n_positive','gamma_unadjusted','gamma_adjusted')]:
 g=gall[gall.flag_close_after_snapshot.eq(0)&gall[count].gt(0)].copy();g['n']=g[count]
 n=g.n.to_numpy(dtype=float);sy=g.sum_y1.to_numpy();sy2=g.sum_y2.to_numpy();N=int(n.sum())
 full,names_full,coding,_=original.design(g,True)
 coding.to_csv(out/(series+'_agency_coding.csv'),index=False)
 previous=[];lastloss=None
 for stage in range(4):
  key=series+'_M'+str(stage)
  allowed=['borough=']+(['complaint_type='] if stage>=1 else [])+(['agency='] if stage>=2 else [])+(['open_data_channel_type=','created_month=','created_weekday='] if stage>=3 else [])
  keep=[j for j,t in enumerate(names_full) if t=='Intercept' or any(t.startswith(a) for a in allowed)]
  names=[names_full[j] for j in keep];X=full[:,keep];p=X.shape[1]
  assert set(previous).issubset(names)
  G=gram(X,n);Gi=inverse(G);assert np.linalg.matrix_rank(G/np.sqrt(np.diag(G))[:,None]/np.sqrt(np.diag(G))[None,:])==p
  if family=='OLS':
   beta=linalg.cho_solve(linalg.cho_factor(G,lower=True),np.asarray(X.T@sy).ravel());mu=np.asarray(X@beta).ravel();H=G
   residual=sy-n*mu;score=np.asarray(X.T@residual).ravel()
   e2=np.maximum(0,sy2-2*mu*sy+n*mu**2);meat=gram(X,e2)
   A=X.multiply(np.sqrt(n)[:,None]);sc=np.sqrt(np.asarray(A.power(2).sum(axis=0)).ravel())
   ans=lsmr(A@sparse.diags(1/sc),sy/np.sqrt(n),atol=1e-13,btol=1e-13,maxiter=10000)
   independent=ans[0]/sc;err=float(np.max(abs(beta-independent)))
   assert err<1e-5
   loss=float(e2.sum());dev=None
  else:
   beta=linalg.cho_solve(linalg.cho_factor(G,lower=True),np.asarray(X.T@(n*np.log(sy/n))).ravel())
   def fun(b):
    eta=np.asarray(X@b).ravel()
    return float(n@eta+np.sum(sy*np.exp(-eta))) if max(abs(eta))<700 else np.inf
   def jac(b):return np.asarray(X.T@(n-sy*np.exp(-np.asarray(X@b).ravel()))).ravel()
   def hess(b):return gram(X,sy*np.exp(-np.asarray(X@b).ravel()))
   for iteration in range(100):
    grad=jac(beta);H=hess(beta);step=linalg.cho_solve(linalg.cho_factor(H,lower=True),grad);rate=1.;f0=fun(beta)
    while rate>2**-30 and fun(beta-rate*step)>f0-1e-4*rate*float(grad@step):rate*=.5
    beta-=rate*step
    if np.max(abs(jac(beta)))/N<1e-10:break
   mu=np.exp(np.asarray(X@beta).ravel());score=-jac(beta);H=hess(beta)
   e2=np.maximum(0,sy2-2*mu*sy+n*mu**2);meat=gram(X,np.maximum(0,sy2/mu**2-2*sy/mu+n))
   direction=np.sin(np.arange(p)+.4)/np.sqrt(p)
   fd=(jac(beta+1e-5*direction)-jac(beta-1e-5*direction))/(2e-5)
   herror=float(np.linalg.norm(fd-H@direction)/np.linalg.norm(H@direction));assert herror<1e-7
   # A second solver uses normalized objective/derivatives and another starting point.
   alt=optimize.minimize(lambda b:fun(b)/N,beta+.01*direction,jac=lambda b:jac(b)/N,hess=lambda b:hess(b)/N,method='trust-exact',options={'gtol':1e-12,'maxiter':100})
   err=float(np.max(abs(alt.x-beta)));assert err<1e-5
   dev=float(2*np.sum(sy/mu-n-g.sum_log_y_positive.to_numpy()+n*np.log(mu)));loss=dev
  score_err=float(np.max(abs(score))/N);assert score_err<1e-8
  if lastloss is not None:assert loss<=lastloss+1e-5
  Hi=inverse(H);V=Hi@meat@Hi*N/(N-p)
  lookup=np.full(len(gall),-1,dtype=int);lookup[g.group_id.to_numpy()]=np.arange(len(g));ind=lookup[day.group_id.to_numpy()];valid=ind>=0
  dg=day.loc[valid];ind=ind[valid];dn=dg[count].to_numpy();dy=dg.sum_y.to_numpy()
  s=dy-dn*mu[ind] if family=='OLS' else dy/mu[ind]-dn
  D=sparse.coo_matrix((s,(ind,dg.day_code.to_numpy())),shape=(len(g),int(day.day_code.max()+1))).tocsr()
  U=(X.T@D).toarray().T;active=np.unique(dg.loc[dn>0,'day_code']);U=U[active];C=len(U);assert C==305
  CV=Hi@(U.T@U)@Hi*C/(C-1)*(N-1)/(N-p)
  se=np.sqrt(np.maximum(0,np.diag(V)));cse=np.sqrt(np.maximum(0,np.diag(CV)))
  cp=2*stats.t.sf(abs(beta/cse),C-1);bi=[names.index('borough='+b) for b in boroughs]
  W,rank=wald(beta,CV,bi);assert rank==4
  hp=original.holm(cp[bi]);t=stats.t.ppf(.975,C-1)
  co=pd.DataFrame({'term':names,'estimate':beta,'robust_se':se,'ci_low':beta-1.959963984540054*se,'ci_high':beta+1.959963984540054*se,'day_cluster_se':cse,'day_cluster_ci_low':beta-t*cse,'day_cluster_ci_high':beta+t*cse,'day_cluster_p_value':cp,'day_cluster_p_holm_4':np.nan})
  co.loc[bi,'day_cluster_p_holm_4']=hp
  co.to_csv(out/(key+'_coefficients.csv'),index=False,float_format='%.17g')
  pd.DataFrame(V,index=names,columns=names).to_csv(out/(key+'_HC1_covariance.csv'),float_format='%.17g')
  pd.DataFrame(CV,index=names,columns=names).to_csv(out/(key+'_cluster_covariance.csv'),float_format='%.17g')
  if previous:
   added=[j for j,tname in enumerate(names) if tname not in previous]
   bw,br=wald(beta,CV,added)
   blocks.append({'series':series,'stage':stage,'added_terms':len(added),'covariance_rank':br,'test_available':bw is not None,'cluster_F':None if bw is None else bw/len(added),'numerator_df':len(added),'denominator_df':304,'p_value':None if bw is None else float(stats.f.sf(bw/len(added),len(added),304)),'loss_change_from_previous':lastloss-loss})
  SSE=float(e2.sum());SST=float(sy2.sum()-sy.sum()**2/N)
  sm={'series':series,'family':family,'stage':stage,'n':N,'p':p,'rank':p,'cluster_days':C,'cluster_F':W/4,'cluster_p':float(stats.f.sf(W/4,4,304)),'rmse':float(np.sqrt(SSE/N)),'r_squared':float(1-SSE/SST) if family=='OLS' else None,'adjusted_r_squared':float(1-(SSE/(N-p))/(SST/(N-1))) if family=='OLS' else None,'gamma_deviance':dev,'deviance_per_df':None if dev is None else dev/(N-p),'negative_predictions':int(n[mu<0].sum()),'max_score_per_observation':score_err,'solver_coefficient_difference':err}
  summaries.append(sm)
  for j,b in enumerate(boroughs):effects.append({'series':series,'stage':stage,'borough':b,**co.iloc[bi[j]].to_dict()})
  oldkey=old0 if stage==0 else old3 if stage==3 else None
  endpoint_error=None
  if oldkey:
   ref=pd.read_csv(source/'tables'/(oldkey+'_coefficients.csv')).set_index('term');ours=co.set_index('term').loc[ref.index]
   endpoint_error=float(np.max(abs(ours.estimate-ref.estimate)));assert endpoint_error<1e-7
   assert np.max(abs(ours.robust_se-ref.robust_se))<1e-7
   if stage==3:assert np.max(abs(ours.day_cluster_se-ref.day_cluster_se))<1e-7
  verification.append({'model':key,'all_passed':True,'n':N,'rank':p,'score_error':score_err,'independent_solver_difference':err,'old_endpoint_difference':endpoint_error})
  print(json.dumps({'model':key,'n':N,'p':p,'solver_difference':err,'endpoint_difference':endpoint_error,'cluster_F':W/4}),flush=True)
  previous=names;lastloss=loss
pd.DataFrame(summaries).to_csv(out/'sequential_model_summaries.csv',index=False,float_format='%.17g')
pd.DataFrame(effects).to_csv(out/'sequential_borough_effects.csv',index=False,float_format='%.17g')
pd.DataFrame(blocks).to_csv(out/'sequential_block_tests.csv',index=False,float_format='%.17g')
(out/'sequential_verification.json').write_text(json.dumps({'all_passed':True,'fitted_stage_models':12,'new_intermediate_fits':6,'existing_endpoints_reproduced':6,'common_sample_within_each_series':True,'nested_column_spaces':True,'all_creation_day_clusters':305,'checks':verification},indent=2)+'\n')
print('ALL 12 STAGED FITS VERIFIED',flush=True)
