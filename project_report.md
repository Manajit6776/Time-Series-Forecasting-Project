# Time Series Forecasting Project Report
**Assignment II - Time Series Forecasting**
**Submission Date: 28/10/2025**

## 1. Dataset Description

- **Dataset Source**: Yahoo Finance
- **Dataset Name**: Apple Inc. (AAPL) Stock Prices
- **Time Period**: January 2, 2020 - December 30, 2024
- **Frequency**: Daily
- **Target Variable**: Closing Price (USD)
- **Total Observations**: 1,257
- **Training Set**: 1,005 observations (80%)
- **Testing Set**: 252 observations (20%)

## 2. Exploratory Data Analysis

### 2.1 Data Overview
The Apple stock price data shows significant variability over the 5-year period:
- **Mean Price**: $151.73
- **Standard Deviation**: $41.90
- **Price Range**: $54.32 to $258.10
- The data exhibits clear upward trends with periods of high volatility

### 2.2 Stationarity Analysis
- **ADF Statistic**: -0.661
- **p-value**: 0.857
- **Conclusion**: The series is non-stationary (p-value > 0.05)
- **Implication**: Differencing required for ARIMA models

### 2.3 Key Patterns Identified
- Strong upward trend from 2020 to 2024
- High volatility during market events
- No clear seasonal patterns (typical for stock prices)
- Autocorrelation patterns suggesting ARIMA suitability

## 3. Model Selection and Implementation

### 3.1 ARIMA(1,1,1) Model
- **Rationale**: Simple model suitable for non-seasonal financial time series
- **Parameters**: 
  - p=1 (AR component)
  - d=1 (differencing for stationarity)
  - q=1 (MA component)
- **Model Fit**: 
  - AIC: 4769.197
  - Log Likelihood: -2381.599

### 3.2 ARIMA(2,1,2) Model
- **Rationale**: More complex model to capture additional autocorrelation patterns
- **Parameters**: 
  - p=2 (AR component)
  - d=1 (differencing for stationarity)
  - q=2 (MA component)
- **Model Fit**: 
  - AIC: 4773.154
  - Log Likelihood: -2381.577

## 4. Forecasting Results

### 4.1 Model Performance Comparison

| Model | MAE | RMSE | MAPE |
|-------|-----|------|------|
| ARIMA(1,1,1) | $24.77 | $28.98 | 11.57% |
| ARIMA(2,1,2) | $24.78 | $28.98 | 11.57% |

### 4.2 Best Performing Model
- **Selected Model**: ARIMA(1,1,1)
- **Reason**: Lower AIC (4769.197 vs 4773.154) and slightly better MAE
- **Performance**: RMSE of $28.98 represents good forecasting accuracy for stock prices

## 5. Error Analysis

### 5.1 Residual Analysis
- Residuals show no clear patterns (white noise)
- Ljung-Box test p-value: 0.98 (no autocorrelation in residuals)
- Residuals approximately normally distributed with slight kurtosis

### 5.2 Model Limitations
1. **Stock Market Complexity**: Stock prices influenced by many external factors
2. **Non-stationarity**: Requires constant model updating
3. **Volatility Clustering**: ARIMA doesn't capture volatility clustering well
4. **Black Swan Events**: Cannot predict unexpected market shocks

### 5.3 Potential Improvements
1. **GARCH Models**: For volatility forecasting
2. **Prophet**: For capturing holidays and special events
3. **Machine Learning**: LSTM neural networks for complex patterns
4. **Ensemble Methods**: Combining multiple models

## 6. Conclusion

The ARIMA(1,1,1) model successfully forecasts Apple stock prices with:
- **RMSE of $28.98** (good accuracy for stock forecasting)
- **MAPE of 11.57%** (reasonable percentage error)
- Statistically significant forecasting capability

The project demonstrates that traditional statistical methods like ARIMA can provide meaningful forecasts for financial time series, though they have limitations in capturing all market complexities.

## 7. Code and Implementation

- **Language**: Python 3.13
- **Key Libraries**: pandas, statsmodels, matplotlib, scikit-learn
- **Visualizations**: Generated EDA plots and forecast results
- **Reproducibility**: Complete code provided in accompanying files