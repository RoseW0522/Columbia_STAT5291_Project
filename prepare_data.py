"""Prepare RQ2 data from the shared frozen RQ1 CSV; no network access or sampling.
Usage: python prepare_data.py SHARED_CSV WORK_DIRECTORY RQ1_DESCRIPTIVE_CSV
Dependencies: pandas, numpy, scipy. Python 3.10 or newer.
"""
import sys, json, hashlib, zipfile, shutil, platform
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.sparse import coo_matrix, csr_matrix, hstack
from scipy.sparse.csgraph import connected_components

EXPECTED_MD5 = '15038f0056e946029471218077dedf81'
BOROUGHS = ['Bronx', 'Brooklyn', 'Manhattan', 'Queens', 'Staten Island']
WEEKDAYS = ['Monday','Tuesday','Wednesday','Thursday','Friday','Saturday','Sunday']

def digest_file(p, alg='sha256'):
    h = hashlib.new(alg)
    with open(p, 'rb') as f:
        for block in iter(lambda:f.read(8*1024*1024), b''): h.update(block)
    return h.hexdigest()

def save_csv(x,p):
    x.to_csv(p,index=False,lineterminator='\n',float_format='%.17g')

def descriptives(x):
    rows=[]
    for b in BOROUGHS:
        y=x.loc[x.borough==b,'closure_time_days']
        qs=y.quantile([.25,.5,.75,.9,.95,.99])
        rows.append(dict(borough=b,n=len(y),mean=y.mean(),sd=y.std(ddof=1),min=y.min(),
                         p25=qs.loc[.25],median=qs.loc[.5],p75=qs.loc[.75],
                         p90=qs.loc[.9],p95=qs.loc[.95],p99=qs.loc[.99],max=y.max()))
    return pd.DataFrame(rows)

def agency_basis(x, label, out):
    # One reference agency per connected component of the observed type-agency graph.
    # This retains the entire estimable additive type + agency column space.
    pairs=x[['complaint_type','agency']].drop_duplicates().copy()
    types=sorted(x.complaint_type.unique()); agencies=sorted(x.agency.unique())
    ti={t:i for i,t in enumerate(types)}; ai={a:i for i,a in enumerate(agencies)}
    a=pairs.complaint_type.map(ti).to_numpy(dtype=np.int64)
    b=pairs.agency.map(ai).to_numpy(dtype=np.int64)+len(types)
    v=len(types)+len(agencies)
    g=coo_matrix((np.ones(2*len(a)),(np.r_[a,b],np.r_[b,a])),shape=(v,v)).tocsr()
    nc,lab=connected_components(g,directed=False)
    counts=x.agency.value_counts(); rows=[]; kept=[]
    for c in range(nc):
        group=[ag for ag in agencies if lab[len(types)+ai[ag]]==c]
        reference=sorted(group,key=lambda ag:(-counts[ag],ag))[0]
        for ag in group:
            include=ag!=reference
            if include: kept.append(ag)
            rows.append(dict(agency=ag,component=c+1,reference_agency=reference,
                             include_indicator=int(include),indicator='agency_'+ag.replace('-', '_') if include else '',n=int(counts[ag])))
    save_csv(pd.DataFrame(rows),out/'tables'/f'agency_basis_{label}.csv')
    # Confirm full rank on all observed joint covariate patterns, without a dense N x P matrix.
    cols=['borough','complaint_type','open_data_channel_type','created_month','created_weekday']
    patterns=x[cols+['agency']].drop_duplicates()
    blocks=[csr_matrix(np.ones((len(patterns),1)))]; names=['Intercept']
    refs={'borough':'Bronx','complaint_type':'Illegal Parking','open_data_channel_type':'ONLINE',
          'created_month':'2026-01','created_weekday':'Monday'}
    for col in cols:
        levels=sorted(x[col].unique()); ref=refs[col]
        assert ref in levels
        for level in levels:
            if level!=ref:
                blocks.append(csr_matrix((patterns[col].to_numpy()==level).astype(float)[:,None]))
                names.append(col+'='+level)
    for ag in sorted(kept):
        blocks.append(csr_matrix((patterns.agency.to_numpy()==ag).astype(float)[:,None]))
        names.append('agency_'+ag.replace('-', '_'))
    X=hstack(blocks,format='csr'); G=(X.T@X).toarray()
    scale=np.sqrt(np.diag(G)); Gn=G/scale[:,None]/scale[None,:]
    ev=np.linalg.eigvalsh(Gn); rank=int((ev>1e-9).sum())
    assert rank==len(names), f'Additional dependencies in {label} design'
    pairs_per_type=pairs.groupby('complaint_type',observed=True).agency.nunique()
    save_csv(pairs.sort_values(['complaint_type','agency']),out/'tables'/f'complaint_agency_pairs_{label}.csv')
    save_csv(pd.DataFrame({'column':names}),out/'tables'/f'design_columns_{label}.csv')
    return dict(complaint_types=len(types),agencies=len(agencies),observed_pairs=len(pairs),
                graph_components=int(nc),multi_agency_complaint_types=int((pairs_per_type>1).sum()),
                naive_type_agency_columns=len(types)+len(agencies)-1,
                type_agency_rank=len(types)+len(agencies)-int(nc),
                retained_agency_indicators=sorted(kept),design_columns=len(names),design_rank=rank,
                unique_joint_patterns=len(patterns),scaled_gram_smallest_eigenvalue=float(ev[0]))

def main():
    source=Path(sys.argv[1]); out=Path(sys.argv[2])
    for d in ['data','tables','code','documents']: (out/d).mkdir(parents=True,exist_ok=True)
    h = hashlib.md5(); sha = hashlib.sha256()
    with source.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            h.update(block); sha.update(block)
    assert h.hexdigest() == EXPECTED_MD5, 'Different RQ1 snapshot; do not silently continue.'
    cols=['unique_key','created_date','closed_date','borough','closure_time_days','agency',
          'complaint_type','open_data_channel_type','location_type','status']
    x=pd.read_csv(source,usecols=cols,
                  dtype={c:'category' for c in cols if c not in
                         ['unique_key','closure_time_days','created_date','closed_date']},
                  float_precision='round_trip',keep_default_na=False,na_values=['','NA'])
    # The frozen creation-window definition is documented in the group report.
    # No API download or replacement of the shared data is performed.
    meta={'window_start_inclusive':'2026-01-01T00:00:00.000',
          'window_end_exclusive':'2026-11-04T17:27:41.000'}
    ref=pd.read_csv(Path(sys.argv[3]),float_precision='round_trip')
    print('Loaded fixed RQ1 snapshot',len(x),flush=True)
    assert len(x)==3158445 and x.unique_key.nunique()==len(x)
    created=pd.to_datetime(x.created_date,format='ISO8601',errors='raise')
    closed=pd.to_datetime(x.closed_date,format='ISO8601',errors='raise')
    y=x.closure_time_days
    time_error=float(np.max(np.abs((closed-created).dt.total_seconds()/86400-y)))
    assert time_error<1e-9 and np.isfinite(y).all() and (y>=0).all()
    assert set(x.borough.unique())==set(BOROUGHS)
    end=pd.Timestamp(meta['window_end_exclusive'])
    assert (created>=pd.Timestamp(meta['window_start_inclusive'])).all() and (created<end).all()
    late=closed>=end
    eligible=~late
    positive=y>0
    zeros=int((~positive).sum()); missing_location=int(x.location_type.isna().sum())
    location_unavailable=x.location_type.isna() | x.location_type.eq('N/A')
    checks=[]; current=descriptives(x)
    for b in BOROUGHS:
        actual=current[current.borough==b].iloc[0]; expected=ref[ref.borough==b].iloc[0]
        for stat in [c for c in ref.columns if c!='borough']:
            delta=float(actual[stat]-expected[stat]); ok=abs(delta)<=1e-8
            checks.append(dict(borough=b,statistic=stat,rq1_value=expected[stat],recomputed_value=actual[stat],difference=delta,passed=ok))
    assert all(t['passed'] for t in checks)
    save_csv(pd.DataFrame(checks),out/'tables'/'eda_consistency_checks.csv')
    save_csv(current,out/'tables'/'borough_eda_rq1.csv')
    save_csv(ref,out/'tables'/'borough_eda_rq1_supplied.csv')
    save_csv(descriptives(x.loc[eligible]),out/'tables'/'borough_eda_ols_audited.csv')
    save_csv(descriptives(x.loc[eligible & positive]),out/'tables'/'borough_eda_gamma.csv')
    status=x.status.value_counts(dropna=False).rename_axis('status').reset_index(name='n')
    save_csv(status,out/'tables'/'status_counts.csv')
    missing=[]
    for c in cols:
        missing.append(dict(variable=c,n_missing=int(x[c].isna().sum()),percent=100*x[c].isna().mean()))
    save_csv(pd.DataFrame(missing),out/'tables'/'source_missingness.csv')
    # Controlled categorical labels only; no free text, precise geography, identifiers, or source timestamps.
    data=x[['borough','closure_time_days','complaint_type','agency','open_data_channel_type','location_type']].copy()
    assert not data.location_type.eq('Missing_Unknown').any()
    data['location_type']=data.location_type.cat.add_categories(['Missing_Unknown'])
    data.loc[location_unavailable,'location_type']='Missing_Unknown'
    data['location_type']=data.location_type.cat.remove_unused_categories()
    for c in ['borough','complaint_type','agency','open_data_channel_type','location_type']:
        assert data[c].notna().all()
    data.insert(0,'source_row',np.arange(1,len(data)+1,dtype=np.int32))
    data['created_month']=created.dt.strftime('%Y-%m').astype('category')
    data['created_weekday']=pd.Categorical.from_codes(created.dt.dayofweek.to_numpy(),WEEKDAYS)
    data['flag_status_closed']=(x.status=='Closed').astype('int8')
    data['flag_close_after_snapshot']=late.astype('int8')
    data['flag_created_before_october']=(created<pd.Timestamp('2026-10-01')).astype('int8')
    data['eligible_ols']=eligible.astype('int8')
    data['eligible_gamma']=(eligible & positive).astype('int8')
    data['flag_zero_duration']=(~positive).astype('int8')
    # No date correction, winsorization, epsilon addition or response transformation.
    save_csv(data,out/'data'/'rq1_compatible.csv')
    save_csv(pd.DataFrame({'source_row':data.source_row,
                           'created_day':created.dt.strftime('%Y-%m-%d')}),
             out/'data'/'calendar_clusters.csv')
    print('Prepared analysis and calendar inputs in temporary storage',flush=True)
    flow=[('RQ1 compatible reference',len(data),0),('OLS audited primary',int(eligible.sum()),int(late.sum())),
          ('Gamma positive primary',int((eligible & positive).sum()),int((eligible & ~positive).sum()))]
    save_csv(pd.DataFrame(flow,columns=['sample','n','removed_from_previous_step']),out/'tables'/'sample_flow.csv')
    save_csv(data.loc[late,['source_row','borough','closure_time_days','flag_close_after_snapshot']],out/'tables'/'date_anomaly.csv')
    sensitivity=[]
    for label,mask in [('RQ1 compatible',np.ones(len(data),dtype=bool)),('Audited primary',eligible),
                       ('Audited strict status Closed',eligible & data.flag_status_closed.eq(1)),
                       ('Audited created before October',eligible & data.flag_created_before_october.eq(1))]:
        sensitivity.append(dict(sample=label,n_ols=int(mask.sum()),n_gamma=int((mask & positive).sum())))
    save_csv(pd.DataFrame(sensitivity),out/'tables'/'sensitivity_sample_sizes.csv')
    for c in ['borough','complaint_type','agency','open_data_channel_type','location_type','created_month','created_weekday']:
        save_csv(data.groupby(c,observed=True).size().rename('n').reset_index(),out/'tables'/f'levels_{c}.csv')
    support=data.groupby(['complaint_type','borough'],observed=True).agg(n=('source_row','size'),n_ols=('eligible_ols','sum'),n_gamma=('eligible_gamma','sum')).reset_index()
    save_csv(support,out/'tables'/'complaint_borough_support.csv')
    designs={label:agency_basis(data.loc[mask],label,out) for label,mask in [('ols',eligible),('gamma',eligible & positive)]}
    q1,q3=y.quantile([.25,.75]);fence=q3+1.5*(q3-q1);q995=y.quantile(.995)
    audit=dict(source_csv_md5=h.hexdigest(),source_csv_sha256=sha.hexdigest(),
        n_rq1=len(data),n_ols=int(eligible.sum()),n_gamma=int((eligible & positive).sum()),zero_durations=zeros,
        n_close_after_snapshot=int(late.sum()),n_not_status_closed=int(data.flag_status_closed.eq(0).sum()),
        n_missing_location=missing_location,n_location_na_literal=int(x.location_type.eq('N/A').sum()),
        n_location_missing_or_na=int(location_unavailable.sum()),n_eda_checks=len(checks),all_eda_checks_pass=True,
        max_timestamp_duration_error_days=time_error,iqr_fence_days=float(fence),n_above_iqr_fence=int((y>fence).sum()),
        q995_days=float(q995),n_above_q995=int((y>q995).sum()),created_min=str(created.min()),created_max=str(created.max()),
        closed_max=str(closed.max()),nominal_window_end_exclusive=str(end),
        fetch_started_utc=meta.get('fetch_started_utc'),fetch_finished_utc=meta.get('fetch_finished_utc'),
        designs=designs,python_version=platform.python_version(),pandas_version=pd.__version__,numpy_version=np.__version__)
    (out/'tables'/'audit_summary.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False)+'\n')
    shutil.copyfile(Path(__file__),out/'code'/'prepare_data.py')
    print(json.dumps(audit,indent=2),flush=True)

if __name__=='__main__':main()
