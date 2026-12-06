"""RQ2 full-sample OLS and Gamma analysis using exact sufficient statistics.

Run from the extracted package: python code/run_analysis.py --root .
Requires numpy, pandas, scipy, matplotlib. No random sampling is used for fitting.
The optional --source-zip creates the calendar lookup on the first build only.
"""
import argparse,json,hashlib,zipfile,platform
from pathlib import Path
import numpy as np
import pandas as pd
import scipy
from scipy import linalg,sparse,stats,optimize,special
from scipy.sparse.csgraph import connected_components

BOROUGHS=['Bronx','Brooklyn','Manhattan','Queens','Staten Island']
REFERENCES={'borough':'Bronx','complaint_type':'Illegal Parking','open_data_channel_type':'ONLINE',
            'created_month':'2026-01','created_weekday':'Monday','location_type':'Missing_Unknown'}

def write(x,p):x.to_csv(p,index=False,float_format='%.17g',lineterminator='\n')
def gram(X,w):return (X.T@X.multiply(np.asarray(w)[:,None])).toarray()
def invert(A):return linalg.cho_solve(linalg.cho_factor(A,lower=True),np.eye(A.shape[0]))
def holm(pvalues):
    pvalues=np.asarray(pvalues,dtype=float);order=np.argsort(pvalues)
    adj=np.minimum(1,np.maximum.accumulate(pvalues[order]*np.arange(len(pvalues),0,-1)))
    result=np.empty(len(pvalues));result[order]=adj
    return result

def ordered_independent_columns(G,tol=1e-10):
    scale=np.sqrt(np.diag(G)); C=G/scale[:,None]/scale[None,:]
    L=np.zeros_like(C);keep=[];r=0
    for j in range(len(C)):
        v=C[j,j]-np.dot(L[j,:r],L[j,:r])
        if v>tol:
            L[j:,r]=(C[j:,j]-L[j:,:r]@L[j,:r])/np.sqrt(v)
            keep.append(j);r+=1
    return keep

def design(g,adjusted,location=False):
    m=len(g);blocks=[sparse.csr_matrix(np.ones((m,1)))];names=['Intercept'];coding=[]
    fields=['borough']
    if adjusted:fields+=['complaint_type','open_data_channel_type','created_month','created_weekday']
    for field in fields:
        levels=sorted(g[field].unique());ref=REFERENCES[field]
        assert ref in levels
        for lev in levels:
            if lev!=ref:
                blocks.append(sparse.csr_matrix((g[field].to_numpy()==lev).astype(float)[:,None]));names.append(field+'='+lev)
    if adjusted:
        # One agency reference in every component of the complaint-agency graph.
        pairs=g[['complaint_type','agency']].drop_duplicates()
        types=sorted(g.complaint_type.unique());agencies=sorted(g.agency.unique())
        a=pairs.complaint_type.map({v:i for i,v in enumerate(types)}).to_numpy(dtype=np.int64)
        b=pairs.agency.map({v:i+len(types) for i,v in enumerate(agencies)}).to_numpy(dtype=np.int64)
        dim=len(types)+len(agencies)
        graph=sparse.coo_matrix((np.ones(2*len(a)),(np.r_[a,b],np.r_[b,a])),shape=(dim,dim)).tocsr()
        nc,labels=connected_components(graph,directed=False)
        acount=g.groupby('agency',observed=True)['n'].sum()
        for component in range(nc):
            aset=[agencies[i] for i in range(len(agencies)) if labels[len(types)+i]==component]
            reference=sorted(aset,key=lambda ag:(-acount[ag],ag))[0]
            for ag in aset:
                coding.append(dict(agency=ag,component=component+1,reference_agency=reference,retained=int(ag!=reference)))
                if ag!=reference:
                    blocks.append(sparse.csr_matrix((g.agency.to_numpy()==ag).astype(float)[:,None]));names.append('agency='+ag)
    if location:
        for lev in sorted(g.location_type.unique()):
            if lev!=REFERENCES['location_type']:
                blocks.append(sparse.csr_matrix((g.location_type.to_numpy()==lev).astype(float)[:,None]));names.append('location_type='+lev)
    X=sparse.hstack(blocks,format='csr');G=gram(X,g.n)
    keep=ordered_independent_columns(G)
    dropped=[names[i] for i in range(len(names)) if i not in keep]
    X=X[:,keep];names=[names[i] for i in keep]
    return X,names,pd.DataFrame(coding),dropped

def prepare(root,source_zip):
    dtype={c:'category' for c in ['borough','complaint_type','agency','open_data_channel_type','location_type','created_month','created_weekday']}
    for c in ['flag_status_closed','flag_close_after_snapshot','flag_created_before_october','eligible_ols','eligible_gamma','flag_zero_duration']:dtype[c]='int8'
    dtype['source_row']='int32'
    x=pd.read_csv(root/'data/rq1_compatible.csv',dtype=dtype,float_precision='round_trip')
    assert len(x)==3158445 and np.array_equal(x.source_row,np.arange(1,len(x)+1))
    calendar=root/'data/calendar_clusters.csv'
    if not calendar.exists():
        if not source_zip:raise ValueError('Calendar lookup missing; supply the original RQ1 ZIP with --source-zip.')
        with zipfile.ZipFile(source_zip) as z:
            member=next(n for n in z.namelist() if n.endswith('/data/clean/nyc311_2026_ytd_closed_clean.csv') and not n.startswith('__MACOSX'))
            h=hashlib.md5()
            with z.open(member) as f:
                for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
            assert h.hexdigest()=='15038f0056e946029471218077dedf81'
            with z.open(member) as f:dates=pd.read_csv(f,usecols=['created_date']).created_date.str[:10]
        assert len(dates)==len(x)
        write(pd.DataFrame({'source_row':x.source_row,'created_day':dates}),calendar)
    dates=pd.read_csv(calendar,dtype={'source_row':'int32','created_day':'category'})
    assert np.array_equal(dates.source_row,x.source_row)
    x['day_code']=dates.created_day.cat.codes.astype('int16')
    write(pd.DataFrame({'day_code':np.arange(len(dates.created_day.cat.categories)),'created_day':dates.created_day.cat.categories}),root/'tables/calendar_cluster_labels.csv')
    y=x.closure_time_days.to_numpy();q995=float(np.quantile(y,.995))
    x['flag_tail995']=(y>q995).astype('int8')
    type_counts=x.complaint_type.value_counts()
    x['flag_rare_type']=x.complaint_type.map(type_counts).astype(int).lt(50).astype('int8')
    keys=list(dtype)[:7]+['flag_status_closed','flag_close_after_snapshot','flag_created_before_october','flag_tail995','flag_rare_type']
    grouped=x.groupby(keys,observed=True,sort=False,dropna=False)
    ids=grouped.ngroup().to_numpy(dtype=np.int32);x['group_id']=ids
    membership=x[['source_row','group_id','eligible_ols','eligible_gamma','flag_status_closed','flag_created_before_october','flag_tail995','flag_rare_type']].copy()
    write(membership,root/'data/model_sample_membership.csv')
    g=grouped.size().rename('n_all').reset_index()
    assert len(g)==ids.max()+1
    # ngroup follows the same group order as size with sort=False.
    assert all(np.array_equal(g[c].to_numpy()[ids[:1000]],x[c].to_numpy()[:1000]) for c in keys)
    k=len(g)
    g.insert(0,'group_id',np.arange(k,dtype=np.int32))
    for power in [1,2,3,4]:g['sum_y'+str(power)]=np.bincount(ids,weights=y**power,minlength=k)
    positive=y>0
    g['n_positive']=np.bincount(ids,weights=positive,minlength=k).astype(np.int64)
    logy=np.zeros_like(y);logy[positive]=np.log(y[positive])
    g['sum_log_y_positive']=np.bincount(ids,weights=logy,minlength=k)
    lo=np.full(k,np.inf);hi=np.full(k,-np.inf)
    np.minimum.at(lo,ids,y);np.maximum.at(hi,ids,y)
    g['min_y']=lo;g['max_y']=hi
    lo_positive=np.full(k,np.inf)
    np.minimum.at(lo_positive,ids[positive],y[positive])
    g['min_y_positive']=np.where(np.isfinite(lo_positive),lo_positive,np.nan)
    day=x.groupby(['group_id','day_code'],observed=True,sort=False).agg(n_all=('source_row','size'),n_positive=('eligible_gamma','sum'),sum_y=('closure_time_days','sum')).reset_index()
    # The future-dated request is positive; eligible_gamma excludes it. Correct
    # its positive count for the RQ1-compatible sensitivity lookup.
    future=x.loc[x.flag_close_after_snapshot.eq(1) & x.closure_time_days.gt(0),['group_id','day_code']]
    for row in future.itertuples(index=False):
        day.loc[(day.group_id==row.group_id)&(day.day_code==row.day_code),'n_positive']+=1
    assert g.n_all.sum()==len(x) and g.n_positive.sum()==positive.sum()
    write(g,root/'data/analysis_sufficient_statistics.csv')
    day.to_csv(root/'data/calendar_sufficient_statistics.csv.gz',index=False,float_format='%.17g',compression='gzip')
    sample_idx=np.linspace(0,len(x)-1,50000,dtype=np.int64)
    diagnostic=x.iloc[sample_idx][['source_row','borough','closure_time_days','group_id','eligible_ols','eligible_gamma']].copy()
    return x,g,day,diagnostic,q995

def fit_one(g_all,day,spec,root,diagnostic):
    key,family,adjusted,rule,location=spec
    mask=np.ones(len(g_all),dtype=bool)
    if rule!='reference':mask &= g_all.flag_close_after_snapshot.eq(0)
    if rule=='strict':mask &=g_all.flag_status_closed.eq(1)
    if rule=='mature':mask &=g_all.flag_created_before_october.eq(1)
    if rule=='tail995':mask &=g_all.flag_tail995.eq(0)
    if rule=='common_types':mask &=g_all.flag_rare_type.eq(0)
    count='n_positive' if (family=='Gamma' or key.startswith('ols_positive')) else 'n_all'
    mask &=g_all[count].gt(0)
    g=g_all.loc[mask].copy().reset_index(drop=True);g['n']=g[count]
    X,names,coding,dropped=design(g,adjusted,location)
    write(pd.DataFrame({'term':names}),root/'tables'/f'{key}_design.csv')
    n=g.n.to_numpy(dtype=float);sy=g.sum_y1.to_numpy();sy2=g.sum_y2.to_numpy()
    sy3=g.sum_y3.to_numpy();sy4=g.sum_y4.to_numpy();N=int(n.sum());p=X.shape[1]
    G=gram(X,n);Ginv=invert(G)
    history=[]
    if family=='OLS':
        beta=Ginv@np.asarray(X.T@sy).ravel();mu=np.asarray(X@beta).ravel()
        score=np.asarray(X.T@(sy-n*mu)).ravel();H=G
        e2=np.maximum(0,sy2-2*mu*sy+n*mu**2)
        meat=gram(X,e2);scale=e2.sum()/(N-p);cov_classical=scale*Ginv
        converged=np.max(np.abs(score))/N<1e-8;iterations=1
    else:
        assert (sy>0).all()
        # Convex Gamma log-link objective: sum(n*eta + sum_y*exp(-eta)).
        beta=Ginv@np.asarray(X.T@(n*np.log(sy/n))).ravel()
        def objective(b):
            eta=np.asarray(X@b).ravel()
            if np.max(np.abs(eta))>700:return np.inf
            return float(n@eta+np.sum(sy*np.exp(-eta)))
        for it in range(100):
            eta=np.asarray(X@beta).ravel();w=sy*np.exp(-eta)
            score=np.asarray(X.T@(w-n)).ravel();H=gram(X,w)
            step=linalg.cho_solve(linalg.cho_factor(H,lower=True),score)
            f0=objective(beta);slope=-float(score@step);rate=1.0
            while rate>2**-30 and objective(beta+rate*step)>f0+1e-4*rate*slope:rate*=.5
            beta=beta+rate*step
            history.append(dict(iteration=it+1,objective=objective(beta),step_size=rate,max_step=float(np.max(np.abs(rate*step))),score_per_observation=float(np.max(np.abs(score))/N)))
            eta=np.asarray(X@beta).ravel();score=np.asarray(X.T@(sy*np.exp(-eta)-n)).ravel()
            if np.max(np.abs(score))/N<1e-10:break
        mu=np.exp(np.asarray(X@beta).ravel());H=gram(X,sy/mu)
        converged=np.max(np.abs(score))/N<1e-8;iterations=it+1
        e2=np.maximum(0,sy2-2*mu*sy+n*mu**2)
        score2=np.maximum(0,sy2/mu**2-2*sy/mu+n)
        meat=gram(X,score2);scale=score2.sum()/(N-p);cov_classical=scale*Ginv
        write(pd.DataFrame(history),root/'tables'/f'{key}_iterations.csv')
    assert converged,f'Failed score check {key}'
    Hinv=invert(H);cov=Hinv@meat@Hinv*(N/(N-p))
    se=np.sqrt(np.maximum(0,np.diag(cov)));z=np.divide(beta,se,out=np.zeros_like(beta),where=se>0)
    coef=pd.DataFrame({'term':names,'estimate':beta,'robust_se':se,'z':z,
                       'p_value':2*stats.norm.sf(abs(z)),'log_p_value':np.log(2)+stats.norm.logsf(abs(z)),
                       'ci_low':beta-1.959963984540054*se,'ci_high':beta+1.959963984540054*se})
    if family=='Gamma':
        coef['mean_ratio']=np.exp(beta);coef['ratio_ci_low']=np.exp(coef.ci_low);coef['ratio_ci_high']=np.exp(coef.ci_high)
    write(coef,root/'tables'/f'{key}_coefficients.csv')
    write(pd.DataFrame(cov,columns=names).assign(term=names),root/'tables'/f'{key}_robust_covariance.csv')
    if len(coding):write(coding,root/'tables'/f'{key}_agency_coding.csv')
    write(pd.DataFrame({'dropped_redundant_column':dropped}),root/'tables'/f'{key}_redundant_columns.csv')
    borough_idx=[names.index('borough='+b) for b in BOROUGHS[1:]]
    b=beta[borough_idx];V=cov[np.ix_(borough_idx,borough_idx)]
    W=float(b@linalg.solve(V,b,assume_a='sym'))
    SSe=float(e2.sum());total=sy2.sum()-sy.sum()**2/N
    cluster_count=None;cluster_W=None;cluster_p=None
    if key in ['ols_adjusted','ols_positive_adjusted','gamma_adjusted']:
        idx=np.full(len(g_all),-1,dtype=np.int32);idx[g.group_id.to_numpy()]=np.arange(len(g))
        lookup=idx[day.group_id.to_numpy()];valid=lookup>=0
        dg=day.loc[valid];ind=lookup[valid]
        dn=dg[count].to_numpy();dy=dg.sum_y.to_numpy()
        residual_score=dy-dn*mu[ind] if family=='OLS' else dy/mu[ind]-dn
        D=sparse.coo_matrix((residual_score,(ind,dg.day_code.to_numpy())),shape=(len(g),int(day.day_code.max()+1))).tocsr()
        U=(X.T@D).toarray().T;active_days=np.unique(dg.loc[dn>0,'day_code'])
        U=U[active_days]
        cluster_count=len(U)
        cv=Hinv@(U.T@U)@Hinv*(cluster_count/(cluster_count-1))*((N-1)/(N-p))
        cse=np.sqrt(np.maximum(0,np.diag(cv)));coef['day_cluster_se']=cse
        # t / F inference uses G-1 cluster degrees of freedom.
        coef['day_cluster_ci_low']=beta-stats.t.ppf(.975,cluster_count-1)*cse
        coef['day_cluster_ci_high']=beta+stats.t.ppf(.975,cluster_count-1)*cse
        coef['day_cluster_p_value']=2*stats.t.sf(np.abs(beta/cse),cluster_count-1)
        coef['day_cluster_p_holm_4']=np.nan
        coef.loc[borough_idx,'day_cluster_p_holm_4']=holm(coef.loc[borough_idx,'day_cluster_p_value'])
        bc=cv[np.ix_(borough_idx,borough_idx)];cluster_W=float(b@linalg.solve(bc,b,assume_a='sym'))
        cluster_p=float(stats.f.sf(cluster_W/4,4,cluster_count-1))
        write(coef,root/'tables'/f'{key}_coefficients.csv')
        write(pd.DataFrame(cv,columns=names).assign(term=names),root/'tables'/f'{key}_day_cluster_covariance.csv')
    # Calibration bins use all records, not the plotting subset.
    order=np.argsort(mu);cum=np.cumsum(n[order]);bins=np.minimum(9,((cum-.5*n[order])/N*10).astype(int))
    calibration=pd.DataFrame({'bin':bins+1,'n':n[order],'observed_total':sy[order],
                              'predicted_total':n[order]*mu[order],'squared_error_total':e2[order]})
    calibration=calibration.groupby('bin',sort=True).sum().reset_index()
    calibration['observed_mean']=calibration.observed_total/calibration.n
    calibration['predicted_mean']=calibration.predicted_total/calibration.n
    calibration['rmse']=np.sqrt(calibration.squared_error_total/calibration.n)
    write(calibration,root/'tables'/f'{key}_calibration.csv')
    # Full-sample leverage and influence summaries can be computed by group.
    leverage=np.empty(len(g))
    for start in range(0,len(g),20000):
        xx=X[start:start+20000].toarray()
        leverage[start:start+len(xx)]=np.einsum('ij,ij->i',xx@Ginv,xx)
    min_y=g.min_y_positive.to_numpy() if count=='n_positive' else g.min_y.to_numpy()
    error2max=np.maximum((min_y-mu)**2,(g.max_y.to_numpy()-mu)**2)
    cook=np.full(len(g),np.nan)
    safe=leverage<1-1e-9
    if family=='OLS':cook[safe]=(error2max[safe]/(p*scale))*leverage[safe]/(1-leverage[safe])**2
    # A full-sample score-based one-step case-deletion measure for Gamma.
    else:
        hessian_lev=np.empty(len(g))
        for start in range(0,len(g),20000):
            xx=X[start:start+20000].toarray();hessian_lev[start:start+len(xx)]=np.einsum('ij,ij->i',xx@Hinv,xx)
        maxscore2=np.maximum((min_y/mu-1)**2,(g.max_y.to_numpy()/mu-1)**2)
        cook[safe]=maxscore2[safe]*hessian_lev[safe]/p
    influence=g[['group_id','borough','complaint_type','agency','n']].copy()
    influence['leverage_per_request']=leverage;influence['max_influence_in_group']=cook
    write(influence.sort_values('max_influence_in_group',ascending=False).head(50),root/'tables'/f'{key}_influence_groups.csv')
    global_mu=np.full(len(g_all),np.nan);global_mu[g.group_id.to_numpy()]=mu
    diagnostic[key+'_fitted']=global_mu[diagnostic.group_id.to_numpy()]
    if family=='Gamma':diagnostic.loc[diagnostic.closure_time_days.le(0),key+'_fitted']=np.nan
    resid3=float(np.sum(sy3-3*mu*sy2+3*mu**2*sy-n*mu**3))
    resid4=float(np.sum(sy4-4*mu*sy3+6*mu**2*sy2-4*mu**3*sy+n*mu**4))
    summary=dict(model=key,family=family,adjusted=adjusted,rule=rule,location_control=location,
        n=N,groups=len(g),parameters=p,rank=p,converged=bool(converged),iterations=iterations,
        max_score_per_observation=float(np.max(abs(score))/N),rmse=float(np.sqrt(SSe/N)),
        response_scale_r_squared=float(1-SSe/total),residual_skewness=resid3/N/(SSe/N)**1.5,
        residual_excess_kurtosis=resid4/N/(SSe/N)**2-3,
        negative_fitted_n=int(n[mu<0].sum()),min_fitted=float(mu.min()),max_fitted=float(mu.max()),
        pearson_dispersion=float(scale),wald_chi2=W,wald_df=4,wald_p=float(stats.chi2.sf(W,4)),
        cluster_days=cluster_count,day_cluster_wald_F=cluster_W/4 if cluster_W is not None else None,
        day_cluster_joint_p=cluster_p,max_leverage=float(leverage.max()),
        n_requests_leverage_above_2p_n=int(n[leverage>2*p/N].sum()),n_requests_leverage_one=int(n[~safe].sum()),
        max_influence=float(np.nanmax(cook)),redundant_columns_dropped=len(dropped))
    if family=='OLS':
        borough_ss=float(b@linalg.solve(Ginv[np.ix_(borough_idx,borough_idx)],b,assume_a='sym'))
        summary['borough_partial_r_squared']=borough_ss/(SSe+borough_ss)
    if family=='Gamma':
        logsum=g.sum_log_y_positive.to_numpy()
        dev=float(2*np.sum(sy/mu-n-logsum+n*np.log(mu)))
        c=float(np.sum(n*np.log(mu)-logsum)/N)
        shape=optimize.brentq(lambda k:np.log(k)-special.digamma(k)-c,1e-8,1e8)
        loglik=float(np.sum((shape-1)*logsum-shape*sy/mu+n*(shape*np.log(shape)-shape*np.log(mu)-special.gammaln(shape))))
        summary.update(gamma_deviance=dev,deviance_per_residual_df=dev/(N-p),gamma_shape_mle=float(shape),gamma_loglik=loglik,gamma_aic=-2*loglik+2*(p+1))
    (root/'tables'/f'{key}_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(key,'N',N,'p',p,'score',summary['max_score_per_observation'],'W',W,'iterations',iterations,flush=True)
    return summary,coef

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',default='.');parser.add_argument('--source-zip');args=parser.parse_args()
    root=Path(args.root)
    for sub in ['data','tables','figures']:(root/sub).mkdir(parents=True,exist_ok=True)
    x,g,day,diagnostic,q995=prepare(root,args.source_zip)
    specs=[('ols_unadjusted','OLS',False,'primary',False),('ols_adjusted','OLS',True,'primary',False),
           ('ols_positive_unadjusted','OLS',False,'primary',False),('ols_positive_adjusted','OLS',True,'primary',False),
           ('gamma_unadjusted','Gamma',False,'primary',False),('gamma_adjusted','Gamma',True,'primary',False),
           ('ols_reference_adjusted','OLS',True,'reference',False),('gamma_reference_adjusted','Gamma',True,'reference',False),
           ('ols_strict_adjusted','OLS',True,'strict',False),('gamma_strict_adjusted','Gamma',True,'strict',False),
           ('ols_mature_adjusted','OLS',True,'mature',False),('gamma_mature_adjusted','Gamma',True,'mature',False),
           ('ols_tail995_adjusted','OLS',True,'tail995',False),('gamma_tail995_adjusted','Gamma',True,'tail995',False),
           ('gamma_location_adjusted','Gamma',True,'primary',True),
           ('ols_common_types_adjusted','OLS',True,'common_types',False),('gamma_common_types_adjusted','Gamma',True,'common_types',False)]
    summaries=[];effects=[]
    for spec in specs:
        summary,coef=fit_one(g,day,spec,root,diagnostic);summaries.append(summary)
        for b in BOROUGHS[1:]:
            row=coef.loc[coef.term.eq('borough='+b)].iloc[0].to_dict()
            effects.append(dict(model=spec[0],family=spec[1],borough=b,n=summary['n'],**row))
    write(pd.DataFrame(summaries),root/'tables/model_summaries.csv')
    write(pd.DataFrame(effects),root/'tables/borough_effects_all_models.csv')
    write(diagnostic,root/'data/diagnostic_plot_records.csv')
    # All ten pairwise contrasts use their full joint covariance, not separate CIs.
    pairs=[]
    for spec in specs[:6]:
        key=spec[0];co=pd.read_csv(root/'tables'/f'{key}_coefficients.csv')
        cv=pd.read_csv(root/'tables'/f'{key}_robust_covariance.csv').drop(columns='term').to_numpy()
        names=co.term.tolist();beta=co.estimate.to_numpy()
        rows=[]
        for j in range(1,5):
            for i in range(j):
                c=np.zeros(len(names));c[names.index('borough='+BOROUGHS[j])]=1
                if i:c[names.index('borough='+BOROUGHS[i])]=-1
                est=float(c@beta);se=float(np.sqrt(c@cv@c));pval=float(2*stats.norm.sf(abs(est/se)))
                rows.append(dict(model=key,family=spec[1],comparison=BOROUGHS[j]+' vs '+BOROUGHS[i],estimate=est,se=se,ci_low=est-1.959963984540054*se,ci_high=est+1.959963984540054*se,p_value=pval))
        order=np.argsort([r['p_value'] for r in rows]);adj=np.maximum.accumulate(np.array([rows[i]['p_value'] for i in order])*np.arange(10,0,-1))
        for idx,padj in zip(order,adj):rows[idx]['p_holm']=float(min(1,padj))
        for r in rows:
            if spec[1]=='Gamma':r.update(mean_ratio=np.exp(r['estimate']),ratio_ci_low=np.exp(r['ci_low']),ratio_ci_high=np.exp(r['ci_high']))
        pairs.extend(rows)
    write(pd.DataFrame(pairs),root/'tables/pairwise_borough_contrasts.csv')
    model_plan=[dict(model=s[0],family=s[1],adjusted=s[2],sample_rule=s[3],location=s[4]) for s in specs]
    write(pd.DataFrame(model_plan),root/'tables/model_plan.csv')
    (root/'tables/model_plan.json').write_text(json.dumps({'models':model_plan,'q995_reference_days':q995,'robust_covariance':'OLS HC1; Gamma observed-Hessian score sandwich with N/(N-p) correction',
         'calendar_cluster_inference':'Creation-day cluster score sandwich, G/(G-1)*(N-1)/(N-p); t(G-1) CIs and F(4,G-1) joint tests',
         'estimation':'Exact full-sample sufficient statistics; no fitting sample or weights adjustment',
         'python':platform.python_version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__},indent=2)+'\n')
    print('COMPLETE',len(specs),'models',flush=True)

if __name__=='__main__':main()
