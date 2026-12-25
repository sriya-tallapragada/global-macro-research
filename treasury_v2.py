"""Incremental model lab. Reads the archived monthly panel; never overwrites it."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge, LinearRegression, ElasticNet
from sklearn.preprocessing import StandardScaler
from scipy.stats import norm
ROOT=Path(__file__).resolve().parent
BASE=['yield_level','slope_10_2','slope_2_3m','yield_momentum_3m','oil_momentum_3m','cpi_yoy','cpi_accel_6m','ip_growth_3m','payroll_growth_3m']
EXTRA=['deficit_debt_pct','public_debt_growth_yoy','term_premium','term_premium_change_3m']
LABELS=dict(zip(BASE+EXTRA,['10Y yield','10Y–2Y spread','2Y–3M spread','Yield momentum (3m)','Oil momentum (3m)','CPI inflation','CPI acceleration','Industrial production growth','Payroll growth','Trailing deficit / public debt (%)','Public debt YoY growth (supply proxy)','10Y fitted term premium (%)','Term premium change (3m)']))
def panel(root=ROOT):
    x=pd.read_csv(root/'results'/'monthly_model_inputs.csv',index_col=0)
    x.index=pd.PeriodIndex(x.index,freq='M')
    x=x.reindex(pd.period_range(x.index.min(),x.index.max(),freq='M'))
    def source(id):
        s=pd.read_csv(root/'raw'/f'{id}.csv',index_col=0)[id]
        s=pd.to_numeric(s,errors='coerce').dropna()
        s.index=pd.to_datetime(s.index).to_period('M')
        # Complete monthly grid before lagging; do not use observations after snapshot.
        s=s.groupby(level=0).last()
        return s.reindex(pd.period_range(s.index.min(),x.index.max(),freq='M'))
    # Fiscal data vintage history unavailable: conservative release delays, not true point-in-time.
    deficit=-source('MTSDS133FMS').rolling(12,min_periods=12).sum().shift(2)
    debt=source('GFDEBTN').shift(6).ffill(limit=2) # quarterly label starts 3 months before end; another 3 months delay
    x['deficit_debt_pct']=100*deficit/debt
    x['public_debt_growth_yoy']=100*debt.pct_change(12,fill_method=None)
    tp=source('THREEFYTP10')
    x['term_premium']=tp.shift(1)
    x['term_premium_change_3m']=tp.diff(3).shift(1)
    return x

def zero(x,t):
    a=t/x.TAU1; b=t/x.TAU2
    fa=-np.expm1(-a)/a; fb=-np.expm1(-b)/b
    return x.BETA0+x.BETA1*fa+x.BETA2*(fa-np.exp(-a))+x.BETA3*(fb-np.exp(-b))

def build_target(x,horizon):
    h=horizon/12; remaining=10-h
    cash=200*np.log1p(x.DGS3MO/200) if horizon==3 else zero(x,h)
    spot=zero(x,10)
    f=(10*spot-h*cash)/remaining
    actual=zero(x,remaining).shift(-horizon)
    return pd.DataFrame({'forward':f,'actual_yield':actual,'actual_bp':100*(actual-f),
        'long_excess':np.exp((10*spot-remaining*actual)/100)-np.exp(h*cash/100)})

def features(x,cols,lag,regime):
    X=x[cols].shift(lag).copy()
    infl=x.cpi_accel_6m.shift(lag)
    growth=x.ip_growth_3m.diff(6).shift(lag)
    flags=pd.DataFrame({'inflation_accelerating':(infl>0).astype(float).where(infl.notna()),
                       'growth_accelerating':(growth>0).astype(float).where(growth.notna())})
    if regime:
        for f in flags:
            X[f]=flags[f]
            for c in cols: X[f'{c} × {f}']=X[c]*flags[f]
    labels=pd.Series(np.select([(infl>0)&(growth>0),(infl>0)&(growth<=0),(infl<=0)&(growth>0)],
                                ['Overheating','Stagflation','Goldilocks'],default='Disinflationary slowdown'),index=x.index)
    labels=labels.where(infl.notna()&growth.notna(),'Unknown')
    return X,labels

def run(x,cols,model='Ridge',horizon=3,lag=0,window=120,regime=False,alpha=10.,start='2001-01'):
    if not cols: raise ValueError('Choose at least one predictor.')
    y=build_target(x,horizon)
    X,labels=features(x,cols,lag,regime)
    trainable=X.join(y.actual_bp).replace([np.inf,-np.inf],np.nan)
    result=[]; last_coef=None
    for t in X.loc[start:].index:
        row=X.loc[[t]]
        if not np.isfinite(row.to_numpy()).all() or not np.isfinite(y.loc[t,'forward']): continue
        # Require realized outcome by previous calendar month; rolling calendar window or expanding.
        tr=trainable.loc[:t-horizon-1]
        if window: tr=tr.loc[t-horizon-window:t-horizon-1]
        tr=tr.dropna()
        if len(tr)<max(60,2*len(X.columns)): continue
        s=StandardScaler().fit(tr[X.columns]); z=s.transform(tr[X.columns])
        estimator=Ridge(alpha=alpha) if model=='Ridge' else LinearRegression() if model=='OLS' else ElasticNet(alpha=alpha/10,l1_ratio=.5,max_iter=10000)
        estimator.fit(z,tr.actual_bp)
        pred=float(estimator.predict(s.transform(row))[0])
        last_coef=pd.Series(estimator.coef_,index=X.columns,name='Coefficient (bp per training SD)')
        result.append(dict(date=t,predicted_bp=pred,forecast_yield=y.loc[t,'forward']+pred/100,
            forward=y.loc[t,'forward'],actual_bp=y.loc[t,'actual_bp'],actual_yield=y.loc[t,'actual_yield'],
            long_excess=y.loc[t,'long_excess'],regime=labels[t],n_train=len(tr),
            no_change_bp=100*(zero(x.loc[[t]],10-horizon/12).iloc[0]-y.loc[t,'forward'])))
    if not result: raise ValueError('Insufficient complete training history. Try fewer variables, expansion, or a longer window.')
    return pd.DataFrame(result).set_index('date'),last_coef

def forecast_stats(p,baseline=None,horizon=3):
    q=p.dropna(subset=['actual_bp']).copy()
    if baseline is not None and horizon==3:
        q=q.join(baseline.rename('original_v1'),how='inner').dropna(subset=['original_v1'])
    if q.empty: raise ValueError('No completed predictions on the comparison sample.')
    q['forward_prediction']=0.
    cols=['predicted_bp','forward_prediction','no_change_bp']+(['original_v1'] if 'original_v1' in q else [])
    rows=[]
    for col in cols:
        err=q[col]-q.actual_bp; loss=q.actual_bp**2-err**2; a=loss.to_numpy()-loss.mean(); n=len(a)
        v=a@a/n
        L=min(max(6,horizon-1),n-1)
        for l in range(1,L+1): v+=2*(1-l/(L+1))*(a[l:]@a[:-l])/n
        pval=2*norm.sf(abs(loss.mean()/np.sqrt(v/n))) if v>0 else np.nan
        rows.append(dict(Model=col,N=n,RMSE=np.sqrt((err**2).mean()),MAE=err.abs().mean(),
             Direction=(np.sign(q[col])==np.sign(q.actual_bp)).mean() if col!='forward_prediction' else np.nan,
             R2_vs_forward=1-(err**2).mean()/(q.actual_bp**2).mean(),HAC_p_vs_forward=pval))
    return pd.DataFrame(rows),q

def backtest(p,horizon=3,threshold=15,cost=10,phase=0):
    q=p.dropna(subset=['actual_bp','long_excess']).copy()
    q=q[q.index.month%horizon==phase].copy()
    if q.empty: raise ValueError('No completed non-overlapping trades.')
    q['position']=np.where(q.predicted_bp<=-threshold,1,np.where(q.predicted_bp>=threshold,-1,0))
    q['strategy']=q.position*q.long_excess-cost/10000*q.position.abs()
    q['always_long']=q.long_excess-cost/10000
    q['always_short']=-q.long_excess-cost/10000
    if 'original_v1' in q:
        s=np.where(q.original_v1<=-threshold,1,np.where(q.original_v1>=threshold,-1,0))
        q['original_strategy']=s*q.long_excess-cost/10000*np.abs(s)
    cols=['strategy','always_long','always_short']+(['original_strategy'] if 'original_strategy' in q else [])
    wealth=(1+q[cols]).cumprod()
    rows=[]
    # Elapsed calendar years include gaps in the matched sample.
    years=(q.index[-1].ordinal-q.index[0].ordinal+horizon)/12
    for col in cols:
        r=q[col]; w=wealth[col]; peak=np.maximum.accumulate(np.r_[1,w])[1:]; annual=12/horizon
        rows.append(dict(Model=col,N=len(r),Annual_return=w.iloc[-1]**(1/years)-1 if w.iloc[-1]>0 else np.nan,
                         Sharpe=r.mean()/r.std()*np.sqrt(annual) if r.std()>0 else np.nan,Max_drawdown=(w/peak-1).min()))
    return q,wealth,pd.DataFrame(rows)
