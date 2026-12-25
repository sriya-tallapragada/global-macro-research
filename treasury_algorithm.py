"""Reproduce the Treasury study. Python 3.10+, numpy pandas scipy scikit-learn matplotlib openpyxl.
Run: python treasury_algorithm.py [--download]
Default uses raw/ files in the supplied research bundle. No API key required.
"""
from pathlib import Path
import sys, subprocess, io, zipfile, re
import numpy as np, pandas as pd
from scipy import stats
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
RAW=ROOT/'raw'; OUT=ROOT/'results'; RAW.mkdir(exist_ok=True); OUT.mkdir(exist_ok=True)
FRED=['DGS10','DGS2','DGS3MO','DCOILWTICO','CPIAUCNS']
URLS={s+'.csv':f'https://fred.stlouisfed.org/graph/fredgraph.csv?id={s}' for s in FRED}
URLS['gsw.csv']='https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv'
for f in ['iptMvMd','employMvMd']:
    URLS[f+'.xlsx']='https://www.philadelphiafed.org/-/media/FRBP/Assets/Surveys-And-Data/real-time-data/data-files/xlsx/'+f+'.xlsx'
if '--download' in sys.argv:
    for name,url in URLS.items():
        subprocess.run(['curl','-fsSL','--retry','2',url,'-o',str(RAW/name)],check=True)
ASOF=pd.Period('2026-11','M'); START=pd.Period('1990-01','M'); TEST=pd.Period('2001-01','M')
H=3; ALPHA=10.; THRESH=15.; COST=.001
def fred(s):
    d=pd.read_csv(RAW/(s+'.csv'),index_col=0,parse_dates=True)
    return pd.to_numeric(d[s],errors='coerce').dropna()
def monthly(s):
    return s.groupby(s.index.to_period('M')).last()
def read_vintage(name):
    # Normalize malformed timestamp metadata in some original XLSX files, without altering cells.
    bio=io.BytesIO()
    with zipfile.ZipFile(RAW/(name+'.xlsx')) as src, zipfile.ZipFile(bio,'w',zipfile.ZIP_DEFLATED) as dst:
        for n in src.namelist():
            b=src.read(n)
            if n=='docProps/core.xml':
                b=re.sub(rb'T (\d):',rb'T0\1:',b)
            dst.writestr(n,b)
    bio.seek(0)
    x=pd.read_excel(bio,index_col=0)
    x.index=pd.PeriodIndex(x.index.astype(str).str.replace(':','-',regex=False),freq='M')
    return x.apply(pd.to_numeric,errors='coerce')
def vintage_growth(x,prefix,months):
    out={}
    for t in pd.period_range('1989-01',ASOF,freq='M'):
        col=f'{prefix}{t.year%100:02d}M{t.month}'
        if col not in x: continue
        s=x[col].loc[:t-1].dropna()
        if len(s) and s.index[-1]-months in s.index:
            end=s.index[-1]; out[t]=100*(s[end]/s[end-months]-1)*(12/months)
    return pd.Series(out,dtype=float)

g=pd.read_csv(RAW/'gsw.csv',skiprows=9,parse_dates=['Date']).set_index('Date')
g=g.dropna(subset=['BETA0','BETA1','BETA2','BETA3','TAU1','TAU2','SVENY10'])
# Use common observed market dates; execute at last common date each month.
d=g.join(pd.concat([fred(s).rename(s) for s in ['DGS10','DGS2','DGS3MO']],axis=1),how='inner').dropna(subset=['DGS10','DGS2','DGS3MO'])
m=d.groupby(d.index.to_period('M')).tail(1).copy()
m['trade_date']=m.index
m.index=m.index.to_period('M')
m=m.loc['1988-01':ASOF]
def zero(m,t):
    # Svensson zero yield, continuously compounded percentage.
    a=t/m.TAU1; b=t/m.TAU2
    fa=-np.expm1(-a)/a; fb=-np.expm1(-b)/b
    return m.BETA0+m.BETA1*fa+m.BETA2*(fa-np.exp(-a))+m.BETA3*(fb-np.exp(-b))
assert np.max(abs(zero(m,10)-m.SVENY10))<.002
# Financing: 3-month Treasury constant maturity converted to continuous rate.
cash=200*np.log1p(m.DGS3MO/200)
# Use a fixed 0.25-year horizon for the three-calendar-month approximation.
m['spot10']=zero(m,10)
m['spot975']=zero(m,9.75)
m['forward975']=(10*m.spot10-.25*cash)/9.75
m['future975']=m.spot975.shift(-H)
m['target_bp']=100*(m.future975-m.forward975)
m['excess_long']=np.exp((10*m.spot10-9.75*m.future975)/100)-np.exp(.25*cash/100)
m['future10par']=m.DGS10.shift(-H)
m['par_change_bp']=100*(m.future10par-m.DGS10)
m['end_date']=m.trade_date.shift(-H)
oil=monthly(fred('DCOILWTICO')); cpi=monthly(fred('CPIAUCNS'))
cpi_yoy=100*cpi.pct_change(12,fill_method=None)
# Each monthly vintage is fully observable by the end of that vintage month.
ip=vintage_growth(read_vintage('iptMvMd'),'IPT',3)
jobs=vintage_growth(read_vintage('employMvMd'),'EMPLOY',3)
# All predictor values lag entry by one full month; CPI waits an extra month
# because reference-month CPI is released the following month.
market=pd.DataFrame({'yield_level':m.DGS10,'slope_10_2':m.DGS10-m.DGS2,
 'slope_2_3m':m.DGS2-m.DGS3MO,'yield_momentum_3m':m.DGS10.diff(3),
 'oil_momentum_3m':100*(oil/oil.shift(3)-1)}).shift(1)
macro=pd.DataFrame({'cpi_yoy':cpi_yoy.shift(1),'cpi_accel_6m':cpi_yoy.diff(6).shift(1),
 'ip_growth_3m':ip,'payroll_growth_3m':jobs}).shift(1)
X=market.join(macro,how='inner')
features=list(X.columns); market_features=list(market.columns)
panel=m.join(X).loc[START:ASOF]
# Lag correlation using development labels fully realized by Dec 2000.
dev=panel.loc[:TEST-1-H]
corr=[]
for f in features:
    for lag in [0,1,3,6]:
        a=pd.concat([dev[f].shift(lag),dev.target_bp],axis=1).dropna()
        corr.append({'feature':f,'additional_lag_months':lag,'pearson_r':a.iloc[:,0].corr(a.iloc[:,1]),'n':len(a)})
corr=pd.DataFrame(corr); corr.to_csv(OUT/'lag_correlations.csv',index=False)
# Initial OLS coefficients, standardized using the development sample only.
a=dev[features+['target_bp']].dropna()
Z=StandardScaler().fit_transform(a[features]); Z=np.column_stack([np.ones(len(Z)),Z])
y=a.target_bp.to_numpy(); b=np.linalg.lstsq(Z,y,rcond=None)[0]; e=y-Z@b
# Newey-West HAC covariance, Bartlett kernel, 6 monthly lags.
S=(Z*e[:,None]).T@(Z*e[:,None])
for l in range(1,7):
    q=(Z[l:]*e[l:,None]).T@(Z[:-l]*e[:-l,None])
    S+=(1-l/7)*(q+q.T)
inv=np.linalg.pinv(Z.T@Z); cov=inv@S@inv*len(y)/(len(y)-Z.shape[1])
se=np.sqrt(np.maximum(0,np.diag(cov)))
coef=pd.DataFrame({'feature':['intercept']+features,'ols_bp_per_sd':b,'HAC_se':se,'p_value':2*stats.t.sf(abs(b/se),len(y)-Z.shape[1])})
coef.to_csv(OUT/'initial_ols_coefficients.csv',index=False)
# Expanding monthly fits. A label must be realized by the PRIOR month end,
# not as of the entry close. No tuning on evaluation outcomes.
rows=[]; coefpath=[]
for t,row in panel.loc[TEST:].iterrows():
    train=panel.loc[:t-H-1].dropna(subset=features+['target_bp'])
    if len(train)<120 or row[features].isna().any(): continue
    preds={}
    for name,cols in [('macro_ridge',features),('market_ridge',market_features)]:
        sc=StandardScaler().fit(train[cols]); model=Ridge(alpha=ALPHA).fit(sc.transform(train[cols]),train.target_bp)
        preds[name]=model.predict(sc.transform(row[cols].to_frame().T.astype(float)))[0]
        if name=='macro_ridge':
            coefpath.append(dict(date=str(t),intercept=model.intercept_,**dict(zip(cols,model.coef_))))
    preds['historical_mean']=train.target_bp.mean()
    preds['forward']=0.
    preds['no_change']=100*(row.spot975-row.forward975)
    preds['momentum']=100*(row.spot975-row.forward975)+100*row.yield_momentum_3m
    rows.append({'date':str(t),'entry_date':row.trade_date,'exit_date':row.end_date,'train_n':len(train),'forward975':row.forward975,'spot10_zero':row.spot10,'par10':row.DGS10,'future975':row.future975,'actual_bp':row.target_bp,'long_excess':row.excess_long,'par_change_bp':row.par_change_bp,**preds})
p=pd.DataFrame(rows).set_index('date'); p.index=pd.PeriodIndex(p.index,freq='M')
p.to_csv(OUT/'monthly_predictions.csv')
pd.DataFrame(coefpath).to_csv(OUT/'ridge_coefficients_over_time.csv',index=False)
panel.to_csv(OUT/'monthly_model_inputs.csv')
ev=p.dropna(subset=['actual_bp']).copy()
models=['macro_ridge','market_ridge','historical_mean','forward','no_change','momentum']
rmse0=np.sqrt(np.mean(ev.actual_bp**2))
forecast=[]
for name in models:
    err=ev[name]-ev.actual_bp; pred=ev[name]
    active=pred.abs()>=THRESH
    forecast.append(dict(model=name,n=len(ev),rmse_bp=np.sqrt(np.mean(err**2)),mae_bp=np.mean(abs(err)),r2_vs_forward=1-np.mean(err**2)/rmse0**2,directional_accuracy=(np.sign(pred)==np.sign(ev.actual_bp)).mean() if name!='forward' else np.nan,active_accuracy=(np.sign(pred[active])==np.sign(ev.actual_bp[active])).mean(),active_n=int(active.sum())))
forecast=pd.DataFrame(forecast); forecast.to_csv(OUT/'forecast_metrics.csv',index=False)
# Non-overlapping quarter cohorts with three calendar start phases as robustness.
# Quarter-end (Mar/Jun/Sep/Dec entry) is the primary predeclared phase 0.
def measure(r):
    w=(1+r).cumprod(); dd=w/np.maximum.accumulate(np.r_[1,w]) [1:]-1
    return dict(n=len(r),annual_return=w.iloc[-1]**(4/len(r))-1,annual_vol=r.std(ddof=1)*2,sharpe=r.mean()/r.std(ddof=1)*2 if r.std(ddof=1)>0 else np.nan,max_drawdown=dd.min(),terminal_wealth=w.iloc[-1])
bt=[]; curves={}; trades=[]
for phase in [0,1,2]:
    q=ev[ev.index.month%3==phase].copy()
    for name in ['macro_ridge','market_ridge','historical_mean','no_change','momentum','always_long','always_short','flat']:
        signal=pd.Series(1 if name=='always_long' else -1 if name=='always_short' else 0,index=q.index) if name in ['always_long','always_short','flat'] else pd.Series(np.where(q[name]<=-THRESH,1,np.where(q[name]>=THRESH,-1,0)),index=q.index)
        for cost in [0,.001,.0025]:
            ret=signal*q.long_excess-cost*abs(signal)
            bt.append(dict(phase=phase,model=name,roundtrip_cost_bp=cost*10000,long_n=int((signal==1).sum()),short_n=int((signal==-1).sum()),flat_n=int((signal==0).sum()),**measure(ret)))
            if phase==0 and cost==COST:
                curves[name]=(1+ret).cumprod()
                for t in q.index:
                    trades.append(dict(entry=str(t),exit=str(t+H),model=name,position=signal[t],net_excess_return=ret[t],long_excess=q.long_excess[t]))
bt=pd.DataFrame(bt);bt.to_csv(OUT/'backtest_metrics.csv',index=False)
trades=pd.DataFrame(trades);trades.to_csv(OUT/'quarterly_trades.csv',index=False)
# Newey-West t-stat for paired squared-error difference; positive favors model.
def hac_t(x,L=6):
    x=np.asarray(x); a=x-x.mean(); v=a@a/len(a)
    for l in range(1,L+1): v+=2*(1-l/(L+1))*(a[l:]@a[:-l])/len(a)
    return x.mean()/np.sqrt(max(v,1e-15)/len(a))
tests=[]
for name in ['macro_ridge','market_ridge','historical_mean','no_change','momentum']:
    loss=ev.actual_bp**2-(ev[name]-ev.actual_bp)**2
    t=hac_t(loss);tests.append({'model':name,'mean_squared_error_advantage':loss.mean(),'HAC_t':t,'approx_two_sided_p':2*stats.norm.sf(abs(t))})
pd.DataFrame(tests).to_csv(OUT/'forecast_tests.csv',index=False)
# Regime/subperiod results (not used for selection).
sub=[]
for name in ['macro_ridge','market_ridge','historical_mean','always_long']:
    a=trades[trades.model==name].copy()
    for lo,hi in [('2001','2007'),('2008','2019'),('2020','2026')]:
        z=a[a.entry.str[:4].between(lo,hi)].net_excess_return
        sub.append(dict(model=name,period=lo+'–'+hi,**measure(z)))
pd.DataFrame(sub).to_csv(OUT/'subperiod_metrics.csv',index=False)
plt.style.use('seaborn-v0_8-whitegrid')
fig,axes=plt.subplots(2,2,figsize=(14,9),layout='constrained')
ax=axes[0,0]; c=corr.pivot(index='feature',columns='additional_lag_months',values='pearson_r')
im=ax.imshow(c.values,vmin=-.5,vmax=.5,cmap='RdBu_r',aspect='auto')
ax.set_xticks(range(len(c.columns)),c.columns);ax.set_yticks(range(len(c.index)),c.index,fontsize=9);ax.set_xlabel('Additional lag (months)');ax.set_title('Development-only correlations with forward miss')
for i in range(len(c.index)):
    for j in range(len(c.columns)): ax.text(j,i,f'{c.iloc[i,j]:.2f}',ha='center',va='center',fontsize=9)
fig.colorbar(im,ax=ax,shrink=.7)
ax=axes[0,1];ax.plot(ev.index.to_timestamp(),ev.actual_bp,color='#94a3b8',lw=1,label='Realized forward miss');ax.plot(ev.index.to_timestamp(),ev.macro_ridge,color='#155e75',lw=1.4,label='Macro + market forecast');ax.axhline(0,color='black',lw=.7);ax.set_ylabel('Basis points');ax.set_title('Out-of-sample forecasts vs realized');ax.legend(fontsize=9)
ax=axes[1,0]
for name,color in [('macro_ridge','#155e75'),('market_ridge','#a16207'),('historical_mean','#7c3aed'),('always_long','#64748b'),('momentum','#dc2626')]:
    s=curves[name]; ax.plot((s.index+H).to_timestamp(),s,label=name,color=color,lw=1.6)
ax.set_title('Quarter-end strategy: hypothetical net excess wealth');ax.set_ylabel('Growth of $1 excess account');ax.legend(fontsize=8)
ax=axes[1,1]; z=forecast.set_index('model').rmse_bp.sort_values();ax.barh(z.index,z,color=['#155e75' if i=='macro_ridge' else '#94a3b8' for i in z.index]);ax.axvline(rmse0,ls='--',color='black',lw=1);ax.set_xlabel('RMSE (bps; lower is better)');ax.set_title('Forecast benchmark comparison')
fig.suptitle('US 10-year Treasury systematic research | 1990–2026',fontsize=17,fontweight='bold')
fig.savefig(OUT/'treasury_research_charts.png',dpi=170);plt.close(fig)
print('panel',panel.index.min(),panel.index.max(),'dev n',len(dev.dropna(subset=features+["target_bp"])),'eval',ev.index.min(),ev.index.max())
print('\nFORECAST\n',forecast.to_string(index=False));print('\nCOEF\n',coef.to_string(index=False));print('\nBACKTEST\n',bt[(bt.phase==0)&(bt.roundtrip_cost_bp==10)].to_string(index=False));print('\nLATEST\n',p.tail(3).to_string());print('\nTESTS\n',pd.DataFrame(tests).to_string(index=False));print('\nCORR\n',c.to_string())
