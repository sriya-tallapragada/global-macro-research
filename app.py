from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Global Macro & Fixed Income Research', layout='wide')
ROOT = Path(__file__).resolve().parent
@st.cache_data
def load(name):
    return pd.read_csv(ROOT / 'results' / (name + '.csv'))

p = load('monthly_predictions')
f = load('forecast_metrics')
b = load('backtest_metrics')
t = load('quarterly_trades')
latest = p.iloc[-1]
base = b.query("phase == 0 and model == 'macro_ridge' and roundtrip_cost_bp == 10").iloc[0]
st.title("Global Macro & Fixed Income Research")
st.caption("Developed by Sriya Tallapraga | University Of Pennsylvania")
st.caption('10-year Treasury • Three-month horizon • Historical research snapshot, not live market data')
st.info('Research objective: Identify and test systematic investment opportunities in government bonds using macroeconomic fundamentals, market-implied expectations and quantitative forecasting.')
a,c,d,e = st.columns(4)
a.metric('Latest 10Y par yield', f'{latest.par10:.2f}%')
c.metric('Market-implied forward', f'{latest.forward975:.3f}%')
d.metric('Macro forecast', f'{latest.forward975 + latest.macro_ridge/100:.3f}%')
e.metric('Forecast vs forward', f'{latest.macro_ridge:+.2f} bp')
st.caption(f'Snapshot: {latest.entry_date}. Forward and forecast refer to the remaining 9.75-year zero-coupon yield in three months.')
research, stats, signals, backtest, lab, methods = st.tabs(['Economic data','Statistical laboratory','Forecasts & signals','Backtesting','Quantitative Model Builder','Methodology'])
with research:
    x = load('monthly_model_inputs').rename(columns={'Unnamed: 0':'month'}).set_index('month')
    choices = ['DGS10','DGS2','DGS3MO','cpi_yoy','cpi_accel_6m','ip_growth_3m','payroll_growth_3m','oil_momentum_3m','slope_10_2','slope_2_3m']
    field = st.selectbox('Economic series', choices)
    st.line_chart(x[field].dropna())
    st.dataframe(x[choices].tail(24), use_container_width=True)
with stats:
    st.subheader('Lagged correlations (initial training sample)')
    lag = load('lag_correlations')
    st.line_chart(lag.pivot(index='additional_lag_months',columns='feature',values='pearson_r'))
    st.subheader('Initial OLS coefficients and HAC inference')
    ols = load('initial_ols_coefficients')
    st.bar_chart(ols.set_index('feature')['ols_bp_per_sd'])
    st.dataframe(ols, use_container_width=True)
    st.caption('Coefficients are basis points per standard deviation. None of the nine predictor coefficients is significant at 5%. Correlation does not establish causation.')
    st.subheader('Walk-forward ridge coefficients')
    st.line_chart(load('ridge_coefficients_over_time').set_index('date').drop(columns='intercept'))
with signals:
    model = st.selectbox('Forecast model', f.model.tolist())
    threshold = st.slider('Illustrative signal threshold (bp)',0,50,15)
    deviation = latest[model]
    signal = 'LONG' if deviation < -threshold else 'SHORT' if deviation > threshold else 'NEUTRAL'
    st.metric('Illustrative latest signal', signal, f'{deviation:+.2f} bp vs forward')
    st.caption('Lower expected yield implies long duration; higher implies short. Changing this threshold does not change the saved backtest.')
    chart = p.set_index('date')[['forward975','future975']].copy()
    chart['model_forecast'] = p.set_index('date').forward975 + p.set_index('date')[model]/100
    st.line_chart(chart)
    st.subheader('Out-of-sample forecast metrics')
    st.dataframe(f, use_container_width=True)
    st.dataframe(load('forecast_tests'), use_container_width=True)
with backtest:
    st.info('Research conclusion (original model): the macro model did not establish a reliable out-of-sample edge over market benchmarks.')
    a,c,d = st.columns(3)
    a.metric('Annualized net excess return', f'{base.annual_return:.2%}')
    c.metric('Sharpe ratio', f'{base.sharpe:.2f}')
    d.metric('Maximum drawdown', f'{base.max_drawdown:.2%}')
    st.caption('Original macro ridge strategy: phase 0, 15 bp threshold, 10 bp round-trip cost; synthetic zero-coupon exposure.')
    selected = st.multiselect('Saved trade series',t.model.unique().tolist(),default=['macro_ridge'])
    if selected:
        returns = t[t.model.isin(selected)].pivot(index='exit',columns='model',values='net_excess_return').sort_index()
        st.line_chart((1+returns).cumprod())
    cost = st.selectbox('Round-trip cost for summary table (bp)', sorted(b.roundtrip_cost_bp.unique()), index=1)
    st.dataframe(b[(b.phase==0)&(b.roundtrip_cost_bp==cost)],use_container_width=True)
    st.subheader('Subperiod performance')
    st.dataframe(load('subperiod_metrics'),use_container_width=True)
with methods:
    st.markdown((ROOT/'README.md').read_text())
    st.image(str(ROOT/'results'/'treasury_research_charts.png'))
    st.download_button('Download original research algorithm', (ROOT/'treasury_algorithm.py').read_bytes(),file_name='treasury_algorithm.py')

# Incremental V2 lab. The five original tabs and original data remain unchanged.
with lab:
    import numpy as np
    import treasury_v2 as v2
    st.header("Build and test a macro model")
    st.caption("Choose assumptions, then run a new expanding/rolling walk-forward regression. Results are exploratory; no trading edge is assumed.")
    st.warning("The added fiscal and fitted term-premium series are current-vintage reconstructions, not verified real-time vintages. Public debt growth is a supply proxy, not actual net marketable issuance. For horizons other than 3 months the fitted short zero yield proxies financing.")
    @st.cache_data
    def load_v2():
        return v2.panel(ROOT)
    @st.cache_data
    def experiment(cols, method, horizon, lag, window, regime, alpha, start):
        return v2.run(load_v2(), list(cols), method, horizon, lag, window, regime, alpha, start)
    with st.form("model_v2"):
        cols=st.multiselect("Predictors",v2.BASE+v2.EXTRA,default=v2.BASE+v2.EXTRA,format_func=lambda k:v2.LABELS[k])
        a,b,c=st.columns(3)
        method=a.selectbox("Regression",["Ridge","OLS","Elastic Net"])
        horizon=b.selectbox("Holding horizon (months)",[1,3,6,12],index=1)
        lag=c.slider("Additional predictor lag (months)",0,12,0)
        a,b,c=st.columns(3)
        window=a.selectbox("Training window (months)",[0,120,180,240],format_func=lambda v:"Expanding" if v==0 else str(v))
        alpha=b.number_input("Regularization (Ridge / Elastic Net)",min_value=0.1,max_value=100.,value=10.)
        start=c.selectbox("Evaluation starts",["2001-01","2008-01","2015-01","2020-01"])
        regime=st.checkbox("Regime interactions: growth and inflation acceleration")
        a,b=st.columns(2)
        cutoff=a.slider("Signal threshold (yield bp)",5,75,15)
        fee=b.slider("Round-trip cost (return bp)",0,50,10)
        submitted=st.form_submit_button("Run model & backtest",type="primary")
    st.caption("Model choices are research experiments, not a pristine new holdout; selecting the best result here can overfit.")
    if submitted or "v2config" not in st.session_state:
        st.session_state["v2config"]=(tuple(cols),method,horizon,lag,window,regime,float(alpha),start,cutoff,fee)
    cfg=st.session_state["v2config"]
    st.write(f"**Active experiment:** {cfg[1]} · {len(cfg[0])} predictors · {cfg[2]} month horizon · {cfg[4] or 'expanding'} window")
    try:
        with st.spinner("Running walk-forward validation..."):
            pred,coeff=experiment(*cfg[:8])
            baseline=p.set_index(pd.PeriodIndex(p.date,freq="M")).macro_ridge if cfg[2]==3 else None
            metrics,matched=v2.forecast_stats(pred,baseline,cfg[2])
            trades,wealth,performance=v2.backtest(matched,cfg[2],cfg[8],cfg[9])
        row=pred.iloc[-1]; score=row.predicted_bp
        a,b,c,d=st.columns(4)
        a.metric("Forecast deviation",f"{score:+.1f} bp")
        b.metric("Model yield",f"{row.forecast_yield:.3f}%")
        c.metric("Break-even forward",f"{row.forward:.3f}%")
        d.metric("Model signal","LONG" if score<=-cfg[8] else "SHORT" if score>=cfg[8] else "NEUTRAL")
        st.caption(f"Forecast origin {pred.index[-1]} | regime: {row.regime} | {int(row.n_train)} training rows. Historical snapshot only.")
        names={"predicted_bp":"Custom V2","forward_prediction":"Market forward","no_change_bp":"Unchanged yield","original_v1":"Original V1"}
        st.subheader("Matched-sample forecast comparison")
        st.dataframe(metrics.assign(Model=metrics.Model.map(names)).round(4),hide_index=True,use_container_width=True)
        st.caption("RMSE in bp; lower is better. HAC p-values test squared-error improvement versus the forward benchmark; not adjusted for repeated experiments.")
        st.bar_chart(metrics.assign(Model=metrics.Model.map(names)).set_index("Model").RMSE)
        st.line_chart(pred[["predicted_bp","actual_bp"]].rename(index=str))
        st.subheader("Latest standardized coefficients")
        st.bar_chart(coeff)
        st.subheader("Development-sample lag correlations")
        X,_=v2.features(load_v2(),list(cfg[0]),cfg[3],False)
        target=v2.build_target(load_v2(),cfg[2]).actual_bp
        dev=X.join(target).loc[:pd.Period(cfg[7],freq="M")-cfg[2]-1]
        correlations=pd.DataFrame({k:{l:dev[k].shift(l).corr(dev.actual_bp) for l in (0,1,3,6,12)} for k in cfg[0]})
        st.line_chart(correlations)
        st.subheader("Non-overlapping strategy performance")
        st.dataframe(performance.round(4),hide_index=True,use_container_width=True)
        st.line_chart(wealth.rename(index=str))
        st.caption("Growth of $1 hypothetical excess account; cost per active trade. Sharpe uses observed holding-period volatility; gaps may affect annualization.")
        st.subheader("Performance by economic regime")
        grouped=matched.assign(error=matched.predicted_bp-matched.actual_bp).groupby("regime").agg(n=("actual_bp","size"),RMSE=("error",lambda a: np.sqrt(np.mean(a*a))))
        st.dataframe(grouped.round(3),use_container_width=True)
        st.download_button("Download custom forecasts",pred.to_csv(),"v2_forecasts.csv","text/csv")
    except (ValueError,FileNotFoundError) as exc:
        st.error(str(exc))
