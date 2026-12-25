from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title='US Treasury | Macro Research', layout='wide')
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
st.title('US Treasury | Systematic Macro Research')
st.caption('10-year Treasury • Three-month horizon • Historical research snapshot, not live market data')
st.info('Research conclusion: the macro model did not establish a reliable out-of-sample edge over market benchmarks.')
a,c,d,e = st.columns(4)
a.metric('Latest 10Y par yield', f'{latest.par10:.2f}%')
c.metric('Market-implied forward', f'{latest.forward975:.3f}%')
d.metric('Macro forecast', f'{latest.forward975 + latest.macro_ridge/100:.3f}%')
e.metric('Forecast vs forward', f'{latest.macro_ridge:+.2f} bp')
st.caption(f'Snapshot: {latest.entry_date}. Forward and forecast refer to the remaining 9.75-year zero-coupon yield in three months.')
research, stats, signals, backtest, methods = st.tabs(['Economic data','Statistical laboratory','Forecasts & signals','Backtesting','Methodology'])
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
