from pathlib import Path
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Global Macro & Fixed Income Research', layout='wide')
ROOT = Path(__file__).resolve().parent
@st.cache_data
def load(name):
    return pd.read_csv(ROOT / 'results' / (name + '.csv'))

# Translate internal data identifiers for display only; never rename model inputs.
FEATURE_NAMES = {
    'DGS10': '10-year U.S. Treasury yield (%)',
    'DGS2': '2-year U.S. Treasury yield (%)',
    'DGS3MO': '3-month U.S. Treasury yield (%)',
    'yield_level': '10-year Treasury yield (lagged)',
    'slope_10_2': '10-year minus 2-year yield spread',
    'slope_2_3m': '2-year minus 3-month yield spread',
    'yield_momentum_3m': '10-year yield change (3 months)',
    'oil_momentum_3m': 'WTI crude oil price change (3 months, %)',
    'cpi_yoy': 'Consumer price inflation (year-over-year, %)',
    'cpi_accel_6m': 'Inflation acceleration (6 months)',
    'ip_growth_3m': 'Industrial production growth (annualized, %)',
    'payroll_growth_3m': 'Nonfarm payroll growth (annualized, %)',
    'deficit_debt_pct': 'Trailing federal deficit / public debt (%)',
    'public_debt_growth_yoy': 'Public debt growth (year-over-year, %)',
    'term_premium': '10-year fitted term premium (%)',
    'term_premium_change_3m': 'Term premium change (3 months)',
    'inflation_accelerating': 'Inflation accelerating',
    'growth_accelerating': 'Growth accelerating',
    'intercept': 'Intercept',
}
MODEL_NAMES = {
    'macro_ridge': 'Macro + market ridge (V1)',
    'market_ridge': 'Market-only ridge',
    'historical_mean': 'Historical average deviation',
    'forward': 'Market-implied forward',
    'no_change': 'Unchanged-yield benchmark',
    'momentum': 'Yield momentum benchmark',
    'always_long': 'Always long',
    'always_short': 'Always short',
    'flat': 'No position',
    'strategy': 'Custom V2 strategy',
    'original_strategy': 'Original V1 strategy',
}
TABLE_NAMES = {
    'model': 'Model', 'feature': 'Economic predictor', 'n': 'Observations',
    'ols_bp_per_sd': 'OLS coefficient (bp per SD)', 'HAC_se': 'HAC standard error',
    'p_value': 'p-value', 'rmse_bp': 'RMSE (bp)', 'mae_bp': 'MAE (bp)',
    'r2_vs_forward': 'Out-of-sample R² vs forward',
    'directional_accuracy': 'Directional accuracy (0–1)',
    'active_accuracy': 'Active-signal accuracy (0–1)', 'active_n': 'Active signals',
    'mean_squared_error_advantage': 'Mean squared-error improvement (bp²)',
    'HAC_t': 'HAC t-statistic', 'approx_two_sided_p': 'Two-sided p-value (approx.)',
    'phase': 'Entry-month phase', 'roundtrip_cost_bp': 'Round-trip cost (return bp)',
    'long_n': 'Long entries', 'short_n': 'Short entries', 'flat_n': 'Neutral entries',
    'annual_return': 'Annualized return (decimal)', 'annual_vol': 'Annualized volatility (decimal)',
    'sharpe': 'Sharpe ratio', 'max_drawdown': 'Maximum drawdown (decimal)',
    'terminal_wealth': 'Ending excess wealth', 'period': 'Period',
    'N': 'Observations', 'RMSE': 'RMSE (bp)', 'MAE': 'MAE (bp)',
    'Direction': 'Directional accuracy (0–1)', 'R2_vs_forward': 'Out-of-sample R² vs forward',
    'HAC_p_vs_forward': 'HAC p-value vs forward', 'Annual_return': 'Annualized return (decimal)',
    'Sharpe': 'Sharpe ratio', 'Max_drawdown': 'Maximum drawdown (decimal)',
}

def feature_label(key):
    return ' × '.join(FEATURE_NAMES.get(part, part) for part in key.split(' × '))

def model_label(key):
    return MODEL_NAMES.get(key, key)

def display_table(frame):
    shown = frame.copy()
    if 'feature' in shown:
        shown['feature'] = shown['feature'].map(feature_label)
    for col in ('model', 'Model'):
        if col in shown:
            shown[col] = shown[col].map(model_label)
    return shown.rename(columns=TABLE_NAMES)

p = load('monthly_predictions')
f = load('forecast_metrics')
b = load('backtest_metrics')
t = load('quarterly_trades')
def signal_label(deviation, threshold=15):
    if pd.isna(deviation):
        return 'UNAVAILABLE'
    return 'LONG' if deviation <= -threshold else 'SHORT' if deviation >= threshold else 'NEUTRAL'

latest = p.iloc[-1]
base = b.query("phase == 0 and model == 'macro_ridge' and roundtrip_cost_bp == 10").iloc[0]
st.title("Global Macro & Fixed Income Research")
st.caption("Developed by Sriya Tallapraga | University Of Pennsylvania")
st.caption('10-year Treasury • Three-month horizon • Historical research snapshot, not live market data')
st.info('Research objective: Identify and test systematic investment opportunities in government bonds using macroeconomic fundamentals, market-implied expectations and quantitative forecasting.')
a,c,d,e,g = st.columns(5)
a.metric('Latest 10Y par yield', f'{latest.par10:.2f}%')
c.metric('Market-implied forward', f'{latest.forward975:.3f}%')
d.metric('Macro forecast', f'{latest.forward975 + latest.macro_ridge/100:.3f}%')
e.metric('Forecast vs forward', f'{latest.macro_ridge:+.2f} bp')
g.metric('V1 model signal', signal_label(latest.macro_ridge))
st.caption('Fixed original model: LONG at −15 bp or below; SHORT at +15 bp or above; otherwise NEUTRAL. Historical research signal, not validated for trading. Adjust scenarios under Forecasts & signals or Quantitative Model Builder.')
st.caption(f'Snapshot: {latest.entry_date}. Forward and forecast refer to the remaining 9.75-year zero-coupon yield in three months.')
research, stats, signals, backtest, lab, methods = st.tabs(['Economic data','Statistical laboratory','Forecasts & signals','Backtesting','Quantitative Model Builder','Methodology'])
with research:
    x = load('monthly_model_inputs').rename(columns={'Unnamed: 0':'month'}).set_index('month')
    choices = ['DGS10','DGS2','DGS3MO','cpi_yoy','cpi_accel_6m','ip_growth_3m','payroll_growth_3m','oil_momentum_3m','slope_10_2','slope_2_3m']
    field = st.selectbox('Economic series', choices, format_func=feature_label)
    st.line_chart(x[field].dropna().rename(feature_label(field)))
    st.dataframe(x[choices].tail(24).rename(columns=feature_label), use_container_width=True)
with stats:
    st.subheader('Lagged correlations (initial training sample)')
    lag = load('lag_correlations')
    st.line_chart(lag.pivot(index='additional_lag_months',columns='feature',values='pearson_r').rename(columns=feature_label).rename_axis('Additional lag (months)'))
    st.subheader('Initial OLS coefficients and HAC inference')
    ols = load('initial_ols_coefficients')
    st.bar_chart(ols.set_index('feature')['ols_bp_per_sd'].rename(index=feature_label).rename('OLS coefficient (bp per SD)'))
    st.dataframe(display_table(ols), use_container_width=True, hide_index=True)
    st.caption('Coefficients are basis points per standard deviation. None of the nine predictor coefficients is significant at 5%. Correlation does not establish causation.')
    st.subheader('Walk-forward ridge coefficients')
    st.line_chart(load('ridge_coefficients_over_time').set_index('date').drop(columns='intercept').rename(columns=feature_label))
with signals:
    model = st.selectbox('Forecast model', f.model.tolist(), format_func=model_label)
    threshold = st.slider('Illustrative signal threshold (bp)',1,50,15)
    deviation = latest[model]
    signal = signal_label(deviation, threshold)
    st.metric('Illustrative latest signal', signal, f'{deviation:+.2f} bp vs forward')
    st.caption('Lower expected yield implies long duration; higher implies short. Changing this threshold does not change the saved backtest.')
    chart = p.set_index('date')[['forward975','future975']].copy()
    chart['model_forecast'] = p.set_index('date').forward975 + p.set_index('date')[model]/100
    st.line_chart(chart.rename(columns={'forward975':'Market-implied forward (%)','future975':'Realized zero-coupon yield (%)','model_forecast':'Model forecast (%)'}))
    st.subheader('Out-of-sample forecast metrics')
    st.dataframe(display_table(f), use_container_width=True, hide_index=True)
    st.dataframe(display_table(load('forecast_tests')), use_container_width=True, hide_index=True)
with backtest:
    st.info('Research conclusion (original model): the macro model did not establish a reliable out-of-sample edge over market benchmarks.')
    a,c,d = st.columns(3)
    a.metric('Annualized net excess return', f'{base.annual_return:.2%}')
    c.metric('Sharpe ratio', f'{base.sharpe:.2f}')
    d.metric('Maximum drawdown', f'{base.max_drawdown:.2%}')
    st.caption('Original macro ridge strategy: phase 0, 15 bp threshold, 10 bp round-trip cost; synthetic zero-coupon exposure.')
    selected = st.multiselect('Saved trade series',t.model.unique().tolist(),default=['macro_ridge'],format_func=model_label)
    if selected:
        returns = t[t.model.isin(selected)].pivot(index='exit',columns='model',values='net_excess_return').sort_index()
        st.line_chart((1+returns).cumprod().rename(columns=model_label))
    cost = st.selectbox('Round-trip cost for summary table (bp)', sorted(b.roundtrip_cost_bp.unique()), index=1)
    st.dataframe(display_table(b[(b.phase==0)&(b.roundtrip_cost_bp==cost)]),use_container_width=True,hide_index=True)
    st.subheader('Subperiod performance')
    st.dataframe(display_table(load('subperiod_metrics')),use_container_width=True,hide_index=True)
with methods:
    st.header('Technical research methodology')
    st.markdown(r"""
### 1. Research question and investment hypothesis

Can publicly available macroeconomic and yield-curve information forecast Treasury yields
more accurately than the yield already embedded in market prices, and translate that
forecast difference into positive hypothetical excess returns after trading costs?

The economic hypothesis is that persistent inflation, growth, monetary-policy expectations
and duration supply alter expected interest rates and risk premia. The empirical relationship
may be unstable or already priced in. A plausible economic story is not evidence of alpha.

### 2. Data universe and feature construction

The original (V1) panel spans January 1990–November 2026, subject to source coverage.
Quotes are aligned to the last common trading date of the month. The nine predictors below
are available only with the indicated observation delays; lags in the correlation chart
are **additional** to these initial delays.

| Predictor | Construction | Observation available at entry month t |
|---|---|---|
| Yield level | 10-year par yield | t−1 |
| 10Y–2Y slope | 10-year minus 2-year par yield | t−1 |
| 2Y–3M slope | 2-year minus 3-month Treasury rate | t−1 |
| Yield momentum | 3-month change of 10-year par yield (percentage points) | t−1 |
| Oil momentum | 3-month WTI percentage change | t−1 |
| CPI inflation | 100 × (CPI / CPI 12 months earlier − 1) | t−2 |
| CPI acceleration | 6-month change in YoY inflation (percentage points) | t−2 |
| Industrial production growth | 3-month simple change × 400 | vintage t−1 |
| Payroll growth | 3-month simple change × 400 | vintage t−1 |

The growth variables use the latest observations reported in the selected historical vintage,
not today's revised series. Multiplying a three-month fractional change by 400 gives a simple
annualized growth rate in percent, not a compounded rate.

**Sources:** [FRED DGS10](https://fred.stlouisfed.org/series/DGS10),
[DGS2](https://fred.stlouisfed.org/series/DGS2), [DGS3MO](https://fred.stlouisfed.org/series/DGS3MO),
[DCOILWTICO](https://fred.stlouisfed.org/series/DCOILWTICO),
[CPIAUCNS](https://fred.stlouisfed.org/series/CPIAUCNS);
[Federal Reserve fitted Treasury curve](https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv);
Philadelphia Fed real-time vintages for [industrial production](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/ipt)
and [employment](https://www.philadelphiafed.org/surveys-and-data/real-time-data-research/employ).
Archived source files are used; the dashboard does not fetch live quotes.

### 3. Market-implied benchmark and forecast target

The 10-year headline yield is a par yield. The strategy instead models a synthetic
zero-coupon Treasury (STRIPS-like). The Federal Reserve's Gürkaynak–Sack–Wright
Svensson curve supplies continuously compounded zero yields at exact maturities.
For maturity $m$, with curve parameters $\beta_0,\ldots,\beta_3,\tau_1,\tau_2$:

$$
L(x)=\frac{1-e^{-x}}{x}
$$

$$
z(m)=\beta_0+\beta_1 L(m/\tau_1)+\beta_2[L(m/\tau_1)-e^{-m/\tau_1}]+\beta_3[L(m/\tau_2)-e^{-m/\tau_2}]
$$

All yields in these equations are annualized percentage points unless otherwise stated.
The three-month cash rate is approximated as $c_t=200\ln(1+\mathrm{DGS3MO}_t/200)$.

Holding a 10-year zero-coupon bond for $h=0.25$ years leaves a 9.75-year zero.
Equating its holding-period return to the cash benchmark gives the break-even forward:

$$
f_t=\frac{10z_t(10)-0.25c_t}{9.75}
$$

The outcome to be predicted, in basis points, is:

$$
y_t=100[z_{t+3}(9.75)-f_t]
$$

The **market-implied forward is a pricing/break-even benchmark**, not a pure forecast
of where yields will actually be. Risk premia, financing conventions and convexity matter.
The macro regression estimates a future deviation from that benchmark; it is a statistical
economic forecast, not a market-implied expectation.

### 4. Statistical research: correlations and regression

For each predictor $x_j$ and additional lag $k\in\{0,1,3,6\}$, compute Pearson's correlation
between $x_{j,t-k}$ and $y_t$ on the initial development sample only:

$$
r_{j,k}=\frac{\operatorname{Cov}(x_{j,t-k},y_t)}
{\sigma(x_{j,t-k})\sigma(y_t)}
$$

This measures historical linear association, not causation. For example, yield level has
$r=-0.363$ at the six-month additional lag (123 observations). Correlations at different lags
are diagnostics, not an automated feature-selection rule.

Initial OLS standardizes the nine predictors using development data, then minimizes squared
residuals. For the walk-forward model, standardize each feature separately within each training
window: $\tilde{x}_{j,t}=(x_{j,t}-\mu_{j,train})/\sigma_{j,train}$.

$$
\widehat y_t=\beta_0+\sum_{j=1}^{9}\beta_j\tilde{x}_{j,t}
$$

OLS estimates the coefficients without regularization. Ridge minimizes the following objective,
with an unpenalized intercept and fixed V1 penalty $\lambda=10$:

$$
\min_{\beta_0,\beta}\sum_{i\in train}(y_i-\beta_0-\tilde x_i^\top\beta)^2+
\lambda\sum_j\beta_j^2
$$

Ridge shrinks coefficients to manage multicollinearity and noisy predictors. A standardized
coefficient measures the predicted change in forward deviation (bp) for a one-training-SD
increase in that feature, holding the others fixed. For illustration, initial OLS CPI inflation
has coefficient +21.72 bp and p = 0.187; yield level has −28.23 bp and p = 0.067.
None of the nine slopes is significant at 5%. Initial OLS uses a Newey–West HAC covariance
estimate with six monthly lags and Bartlett weights, allowing for overlapping targets and
serial dependence. The intercept is separate from this nine-slope conclusion.

### 5. Walk-forward design and information timing

- Initial development: 129 complete rows ending September 2000 (outcomes observable by December 2000).
- First evaluation origin: January 2001. Forecasts continue through November 2026.
- At origin t, a three-month target from origin t−4 or earlier is known by t−1. More recent
  outcomes are excluded from training.
- Require at least 120 complete historical training rows in V1. Fit the scaler and ridge using
  only those rows. Expand the window and refit at every eligible monthly origin.
- Compute the forecast from the available predictor row; do not refit using future outcomes.
- Validate against 307 completed matched monthly forecasts. The last three months' outcomes
  cannot be realized within the snapshot; November 2025 is omitted because of missing inputs.
- Forecast evaluation uses overlapping monthly targets; portfolio backtests use non-overlapping
  holding periods. The baseline main backtest has 102 quarter-end entries.
- V1 uses fixed alpha 10, threshold 15 bp, and round-trip cost 10 return-bp; these values were
  not selected by optimizing the reported evaluation results.

### 6. Convert forecasts into long/short signals

The forward-plus-macro yield forecast is $\widehat z_{t+3}=f_t+\widehat y_t/100$.
A negative deviation indicates an expected yield below the break-even forward and hence a
higher expected bond price; a positive deviation indicates the opposite.

$$
s_t=\begin{cases}
+1 & \widehat y_t\leq -15\quad(\text{LONG})\\
-1 & \widehat y_t\geq +15\quad(\text{SHORT})\\
0 & |\widehat y_t|<15\quad(\text{NEUTRAL})
\end{cases}
$$

The 15 bp threshold is a heuristic in **yield** units, not the 10 bp return transaction cost.
The top dashboard shows the fixed V1 rule; the Forecasts & signals tab allows alternative
saved models and thresholds for illustration. The Model Builder applies its selected rule
to a new walk-forward backtest. A monthly snapshot signal is not necessarily a position in
the primary quarter-end strategy. November 2026 is an illustrative signal origin, not a
quarter-end rebalance or a live investment recommendation.

### 7. Backtesting and risk metrics

For the synthetic zero, the gross long excess return over cash is

$$
R_t^{long}=\exp\left(\frac{10z_t(10)-9.75z_{t+3}(9.75)}{100}\right)
-\exp\left(\frac{0.25c_t}{100}\right)
$$

$$
r_t=s_tR_t^{long}-0.001|s_t|
$$

A short is modeled as the negative of the long excess return, assuming symmetric financing.
A neutral trade earns zero excess return and incurs no cost. Each nonzero position incurs a
10 return-bp round-trip cost; 0 and 25 bp alternatives are reported. Compounded excess
wealth is $W_T=\prod_t(1+r_t)$, not total funded portfolio wealth.

For N non-overlapping quarterly observations in the primary V1 phase:
- Annual compounded excess return = $W_T^{4/N}-1$.
- Annualized volatility = $2\operatorname{SD}(r)$; Sharpe = $2\bar r/\operatorname{SD}(r)$.
- Maximum drawdown = largest peak-to-trough percentage loss, including initial wealth of 1.
- Return statistics do not include collateral interest, actual bid/ask quotes, short-borrow
  fees, margin, leverage or an executable Treasury futures roll.

### 8. Benchmark selection and empirical evidence

Forecasts are measured in bp of the forward deviation. Comparisons include the market
forward (zero deviation), unchanged yield, historical-mean deviation, market-only ridge and
yield momentum. Directional accuracy refers to the sign of the **forward miss**, not simply
whether the headline par yield rises or falls.

$$
RMSE=\sqrt{\frac1N\sum_i(\widehat y_i-y_i)^2},\qquad
MAE=\frac1N\sum_i|\widehat y_i-y_i|
$$

$$
R^2_{OOS}=1-\frac{\sum_i(y_i-\widehat y_i)^2}{\sum_i y_i^2}
$$

A negative out-of-sample R² means the forward benchmark has lower squared forecast error.
The paired HAC loss-difference test evaluates mean squared-error improvement over the
forward: $d_i=y_i^2-(y_i-\widehat y_i)^2$. Positive values favor the model.
Six monthly HAC lags in V1 account for dependence; p-values are approximate and not
multiple-testing adjusted.
""")
    st.dataframe(display_table(f[['model','n','rmse_bp','mae_bp','r2_vs_forward','directional_accuracy','active_n','active_accuracy']].round(4)),hide_index=True,use_container_width=True)
    st.markdown("""
**Original V1 findings:** RMSE 47.40 bp versus 46.28 bp for the forward and 44.72 bp
for unchanged yield. Out-of-sample R² = −4.90%; HAC p = 0.399 against forward. Directional
accuracy = 54.07% across 307 completed forecasts, with 57.14% accuracy on 91 non-neutral
monthly signals. The unchanged-yield benchmark has an unadjusted HAC p = 0.044 versus
forward; this is not proof of a durable trading edge.

**Trading findings:** the primary quarter-end strategy had 13 long, 14 short and 75 neutral
entries. Annual compounded excess return = 0.45%, annual volatility = 5.47%, Sharpe = 0.11,
maximum drawdown = −20.83%. Always-long returned 2.21% with Sharpe 0.27 on the same dates
and cost convention, while exposing the portfolio to greater duration risk.
The macro strategy's annual excess return declined to 0.29% at 25 bp cost.
Subperiod annual excess returns: 2001–07 +1.73%, 2008–19 +0.78%, 2020–26 −1.50%.
The result does not establish a reliable investable edge.
""")
    st.markdown(r"""
### 9. V2: fiscal policy, term premium and regime-aware experiments

V2 retains all nine V1 candidates and adds four features:

| New feature | Computation / timing |
|---|---|
| Trailing deficit / debt | Negative 12-month sum of federal surplus/deficit, lagged 2 months, divided by lagged debt × 100 |
| Public debt growth | Annual growth of quarterly public debt; six-month lag from quarter-start observation label, carry forward up to two months |
| 10Y term premium | Fitted term premium, lagged one month |
| Term-premium change | Three-month change in fitted term premium, lagged one month |

Sources: [MTSDS133FMS](https://fred.stlouisfed.org/series/MTSDS133FMS),
[GFDEBTN](https://fred.stlouisfed.org/series/GFDEBTN),
[THREEFYTP10](https://fred.stlouisfed.org/series/THREEFYTP10).

The Model Builder allows OLS, ridge and Elastic Net (L1 ratio 0.5; sklearn alpha =
selected alpha divided by 10), a 1/3/6/12-month holding horizon, additional feature lags,
expanding or rolling windows, and optional regime interactions. For general horizon h
in years, the remaining maturity is 10−h; substitute that maturity and the relevant
cash benchmark in the forward and return formulas above. Outside three months, the
fitted short zero yield approximates financing.

Regimes use the sign of CPI acceleration and the sign of the six-month change in
industrial production growth (overheating, stagflation, Goldilocks or disinflationary
slowdown); optional interaction columns multiply each selected feature by each binary
acceleration indicator. V2 requires max(60, 2 × number of transformed predictor columns)
complete training rows, uses training data through t−horizon−1, and compares completed
forecasts on a matched sample. Regime labels are descriptive, not causal economic states.

**Default expanding V2 (13 predictors, three months, Ridge alpha 10, no interactions):**
307 matched forecasts, RMSE 49.16 bp, direction 50.81%, R² versus forward −12.86%,
HAC p = 0.034 (unadjusted, worse than the forward); quarter-end annual excess return
0.58%, Sharpe 0.14, drawdown −19.27%. Thus V2 also fails to establish a reliable alpha
and worsens forecast accuracy relative to V1.

### 10. Limitations and next research steps

- Readily accessible historical data are not automatically point-in-time. The GSW fitted
  curve was first published in 2006; its reconstructed history, current-vintage CPI,
  newly added fiscal data and term-premium estimates can embed revisions or hindsight.
  Real-time macro vintages and observation lags reduce but do not eliminate this risk.
- Total public debt is a supply proxy, not net marketable Treasury issuance.
- Forward pricing embeds premia and is not a consensus macro forecast. The model does
  not include actual survey surprises, futures-implied policy paths or executable prices.
- Repeatedly choosing predictors, horizons or thresholds in the builder creates data-mining
  risk. Use nested walk-forward tuning and reserve a genuinely untouched holdout before
  making an investment-performance claim.
- Test real-time releases and surprises, auction net issuance, liquidity, duration-normalized
  risk sizing and actual STRIPS/futures execution costs in a later independent experiment.
- Negative or mixed findings are retained rather than selecting only the best outcomes.

### 11. Reproduce the research

Use the archived raw inputs and existing Python scripts:

```bash
pip install -r requirements.txt
python treasury_algorithm.py
streamlit run app.py
```

The original script writes CSVs and charts to results/. The optional --download flag
refreshes original source files, but the sample cutoff remains November 2026; subsequently
revised source data may change results. V2 reads the saved monthly input panel plus the
three additional raw files, and its experiments do not overwrite the V1 archive.
The dashboard includes downloads for the research code and V2 forecasts.
""")
    st.image(str(ROOT/'results'/'treasury_research_charts.png'), caption='Original archived research figure; internal variable codes are retained for reproducibility.')
    st.download_button('Download original research algorithm', (ROOT/'treasury_algorithm.py').read_bytes(),file_name='treasury_algorithm.py')
    st.download_button('Download V2 model code', (ROOT/'treasury_v2.py').read_bytes(),file_name='treasury_v2.py')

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
        cols=st.multiselect("Predictors",v2.BASE+v2.EXTRA,default=v2.BASE+v2.EXTRA,format_func=feature_label)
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
        d.metric("Model signal",signal_label(score,cfg[8]))
        st.caption(f"Forecast origin {pred.index[-1]} | regime: {row.regime} | {int(row.n_train)} training rows. Historical snapshot only.")
        names={"predicted_bp":"Custom V2","forward_prediction":"Market forward","no_change_bp":"Unchanged yield","original_v1":"Original V1"}
        st.subheader("Matched-sample forecast comparison")
        st.dataframe(display_table(metrics.assign(Model=metrics.Model.map(names)).round(4)),hide_index=True,use_container_width=True)
        st.caption("RMSE in bp; lower is better. HAC p-values test squared-error improvement versus the forward benchmark; not adjusted for repeated experiments.")
        st.bar_chart(metrics.assign(Model=metrics.Model.map(names)).set_index("Model").RMSE)
        st.line_chart(pred[["predicted_bp","actual_bp"]].rename(index=str,columns={"predicted_bp":"Forecast deviation (bp)","actual_bp":"Realized deviation (bp)"}))
        st.subheader("Latest standardized coefficients")
        st.bar_chart(coeff.rename(index=feature_label))
        st.subheader("Development-sample lag correlations")
        X,_=v2.features(load_v2(),list(cfg[0]),cfg[3],False)
        target=v2.build_target(load_v2(),cfg[2]).actual_bp
        dev=X.join(target).loc[:pd.Period(cfg[7],freq="M")-cfg[2]-1]
        correlations=pd.DataFrame({k:{l:dev[k].shift(l).corr(dev.actual_bp) for l in (0,1,3,6,12)} for k in cfg[0]})
        st.line_chart(correlations.rename(columns=feature_label).rename_axis("Additional lag (months)"))
        st.subheader("Non-overlapping strategy performance")
        st.dataframe(display_table(performance.round(4)),hide_index=True,use_container_width=True)
        st.line_chart(wealth.rename(index=str,columns=model_label))
        st.caption("Growth of $1 hypothetical excess account; cost per active trade. Sharpe uses observed holding-period volatility; gaps may affect annualization.")
        st.subheader("Performance by economic regime")
        grouped=matched.assign(error=matched.predicted_bp-matched.actual_bp).groupby("regime").agg(n=("actual_bp","size"),RMSE=("error",lambda a: np.sqrt(np.mean(a*a))))
        st.dataframe(grouped.round(3).rename(columns={"n":"Observations","RMSE":"RMSE (bp)"}).rename_axis("Economic regime"),use_container_width=True)
        st.download_button("Download custom forecasts",pred.to_csv(),"v2_forecasts.csv","text/csv")
    except (ValueError,FileNotFoundError) as exc:
        st.error(str(exc))
