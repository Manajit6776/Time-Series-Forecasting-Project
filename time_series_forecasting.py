# Time Series Forecasting Project
# Assignment II - Complete Implementation

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Time series specific libraries
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

# For dataset (using Yahoo Finance for stock data as example)
import yfinance as yf

print("All packages imported successfully!")

class TimeSeriesForecaster:
    def __init__(self):
        self.data = None
        self.train = None
        self.test = None
        self.model = None
        self.forecast = None
        
    def load_dataset(self):
        """
        Load a real-world time series dataset
        Using Apple stock price data from Yahoo Finance
        """
        print("Loading Apple Inc. (AAPL) stock price data...")
        
        # Download Apple stock data
        ticker = "AAPL"
        start_date = "2020-01-01"
        end_date = "2024-12-31"
        
        data = yf.download(ticker, start=start_date, end=end_date)
        
        # Use 'Close' price for forecasting
        self.data = data['Close']
        
        print(f"Dataset loaded successfully!")
        print(f"Date range: {self.data.index.min()} to {self.data.index.max()}")
        print(f"Total observations: {len(self.data)}")
        print(f"Sample data:\n{self.data.head()}")
        
        return self.data
    
    def exploratory_data_analysis(self):
        """
        Perform exploratory data analysis (EDA)
        """
        print("\n" + "="*50)
        print("EXPLORATORY DATA ANALYSIS")
        print("="*50)
        
        # Basic statistics
        print("\nBasic Statistics:")
        print(self.data.describe())
        
        # Create EDA plots
        plt.figure(figsize=(15, 12))
        
        # 1. Time series plot
        plt.subplot(3, 2, 1)
        plt.plot(self.data, label='AAPL Closing Price', color='blue')
        plt.title('Apple Stock Price - Time Series')
        plt.xlabel('Date')
        plt.ylabel('Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 2. Distribution
        plt.subplot(3, 2, 2)
        plt.hist(self.data, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('Price Distribution')
        plt.xlabel('Price ($)')
        plt.ylabel('Frequency')
        plt.grid(True, alpha=0.3)
        
        # 3. Rolling statistics
        plt.subplot(3, 2, 3)
        rolling_mean = self.data.rolling(window=30).mean()
        rolling_std = self.data.rolling(window=30).std()
        plt.plot(self.data, label='Original', alpha=0.7)
        plt.plot(rolling_mean, label='30-Day Rolling Mean', color='red', linewidth=2)
        plt.plot(rolling_std, label='30-Day Rolling Std', color='green', linewidth=2)
        plt.title('Rolling Mean & Standard Deviation')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 4. Seasonal decomposition
        try:
            plt.subplot(3, 2, 4)
            # For daily stock data, use period=252 (trading days in a year)
            decomposition = seasonal_decompose(self.data.dropna(), model='additive', period=min(252, len(self.data)//2))
            decomposition.trend.plot(ax=plt.gca(), color='orange')
            plt.title('Trend Component')
            plt.grid(True, alpha=0.3)
        except Exception as e:
            print(f"Seasonal decomposition failed: {e}")
            plt.subplot(3, 2, 4)
            plt.text(0.5, 0.5, 'Seasonal decomposition\nnot available', 
                    ha='center', va='center', transform=plt.gca().transAxes)
            plt.title('Trend Component')
        
        # 5. ACF plot
        plt.subplot(3, 2, 5)
        plot_acf(self.data.dropna(), ax=plt.gca(), lags=40)
        plt.title('Autocorrelation Function (ACF)')
        plt.grid(True, alpha=0.3)
        
        # 6. PACF plot
        plt.subplot(3, 2, 6)
        plot_pacf(self.data.dropna(), ax=plt.gca(), lags=40)
        plt.title('Partial Autocorrelation Function (PACF)')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('eda_plots.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Stationarity test
        self._check_stationarity()
        
    def _check_stationarity(self):
        """
        Check stationarity using Augmented Dickey-Fuller test
        """
        print("\nStationarity Test (Augmented Dickey-Fuller):")
        result = adfuller(self.data.dropna())
        print(f'ADF Statistic: {result[0]:.6f}')
        print(f'p-value: {result[1]:.6f}')
        print(f'Critical Values:')
        for key, value in result[4].items():
            print(f'  {key}: {value:.3f}')
        
        if result[1] <= 0.05:
            print("Result: Series is stationary (reject null hypothesis)")
        else:
            print("Result: Series is non-stationary (fail to reject null hypothesis)")
    
    def prepare_data(self, test_size=0.2):
        """
        Split data into training and testing sets
        """
        print(f"\nSplitting data: {test_size*100}% for testing")
        
        split_index = int(len(self.data) * (1 - test_size))
        self.train = self.data[:split_index]
        self.test = self.data[split_index:]
        
        print(f"Training set: {len(self.train)} observations")
        print(f"Testing set: {len(self.test)} observations")
        print(f"Training period: {self.train.index.min()} to {self.train.index.max()}")
        print(f"Testing period: {self.test.index.min()} to {self.test.index.max()}")
        
    def build_arima_model(self, order=(1,1,1)):
        """
        Build and train ARIMA model
        """
        print(f"\nBuilding ARIMA{order} model...")
        
        try:
            self.model = ARIMA(self.train, order=order)
            self.model_fitted = self.model.fit()
            print("ARIMA model trained successfully!")
            print(self.model_fitted.summary())
        except Exception as e:
            print(f"Error in ARIMA model: {e}")
            
    def build_sarima_model(self, order=(1,1,1), seasonal_order=(1,1,1,12)):
        """
        Build and train SARIMA model
        """
        print(f"\nBuilding SARIMA{order}{seasonal_order} model...")
        
        try:
            self.model = SARIMAX(self.train, order=order, seasonal_order=seasonal_order)
            self.model_fitted = self.model.fit(disp=False)
            print("SARIMA model trained successfully!")
            print(self.model_fitted.summary())
        except Exception as e:
            print(f"Error in SARIMA model: {e}")
    
    def forecast_values(self, steps=None):
        """
        Forecast future values - FIXED VERSION
        """
        if steps is None:
            steps = len(self.test)
            
        print(f"\nForecasting {steps} future values...")
        
        try:
            # Get forecast
            forecast_result = self.model_fitted.forecast(steps=steps)
            
            # Handle different return types and ensure 1D array
            if hasattr(forecast_result, 'predicted_mean'):
                self.forecast = forecast_result.predicted_mean.values
            elif isinstance(forecast_result, (pd.Series, pd.DataFrame)):
                self.forecast = forecast_result.values.flatten()
            else:
                self.forecast = np.array(forecast_result).flatten()
                
            # Ensure we have the right number of forecasts
            if len(self.forecast) > steps:
                self.forecast = self.forecast[:steps]
                
            print("Forecast completed!")
            return self.forecast
            
        except Exception as e:
            print(f"Error in forecasting: {e}")
            return None
    
    def evaluate_model(self):
        """
        Evaluate model performance using multiple metrics - FIXED VERSION
        """
        if self.forecast is None or len(self.test) == 0:
            print("No forecast or test data available for evaluation")
            return None
            
        try:
            # Ensure both are 1D numpy arrays
            forecast_values = np.array(self.forecast).flatten()
            test_values = np.array(self.test.values).flatten()
            
            # Make sure they have the same length
            min_length = min(len(forecast_values), len(test_values))
            forecast_values = forecast_values[:min_length]
            test_values = test_values[:min_length]
            
            # Calculate error metrics
            mae = mean_absolute_error(test_values, forecast_values)
            mse = mean_squared_error(test_values, forecast_values)
            rmse = np.sqrt(mse)
            
            # Handle division by zero in MAPE
            with np.errstate(divide='ignore', invalid='ignore'):
                mape = np.mean(np.abs((test_values - forecast_values) / test_values)) * 100
                mape = np.nan_to_num(mape, nan=100.0)  # Replace NaN with 100%
            
            print("\n" + "="*50)
            print("MODEL EVALUATION METRICS")
            print("="*50)
            print(f"Mean Absolute Error (MAE): ${mae:.2f}")
            print(f"Mean Squared Error (MSE): ${mse:.2f}")
            print(f"Root Mean Squared Error (RMSE): ${rmse:.2f}")
            print(f"Mean Absolute Percentage Error (MAPE): {mape:.2f}%")
            
            return {'MAE': mae, 'MSE': mse, 'RMSE': rmse, 'MAPE': mape}
            
        except Exception as e:
            print(f"Error in model evaluation: {e}")
            return None
    
    def plot_results(self):
        """
        Create comprehensive visualization of results - FIXED VERSION
        """
        if self.forecast is None:
            print("No forecast available to plot")
            return
            
        plt.figure(figsize=(15, 10))
        
        # Convert forecast to proper 1D array
        forecast_values = np.array(self.forecast).flatten()
        
        # 1. Actual vs Forecast
        plt.subplot(2, 2, 1)
        plt.plot(self.train.index, self.train.values, label='Training Data', color='blue', alpha=0.7)
        
        if len(self.test) > 0:
            # Create forecast index aligned with test data
            forecast_index = self.test.index[:len(forecast_values)]
            plt.plot(self.test.index, self.test.values, label='Actual Test Data', color='green', alpha=0.8)
            plt.plot(forecast_index, forecast_values, label='Forecast', color='red', linestyle='--', linewidth=1.5)
        
        plt.title('Actual vs Forecast Values')
        plt.xlabel('Date')
        plt.ylabel('Price ($)')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        # 2. Residuals
        plt.subplot(2, 2, 2)
        if hasattr(self.model_fitted, 'resid'):
            residuals = self.model_fitted.resid
            plt.plot(residuals, color='purple', alpha=0.7)
            plt.axhline(y=0, color='red', linestyle='--', alpha=0.5)
            plt.title('Model Residuals')
            plt.xlabel('Time')
            plt.ylabel('Residuals')
            plt.grid(True, alpha=0.3)
        
        # 3. Forecast error - FIXED: Ensure errors is 1D array
        plt.subplot(2, 2, 3)
        if len(self.test) > 0 and len(forecast_values) > 0:
            errors = self.test.values[:len(forecast_values)] - forecast_values
            errors = np.array(errors).flatten()  # Force to 1D
            
            plt.hist(errors, bins=30, alpha=0.7, color='coral', edgecolor='black')
            plt.axvline(x=0, color='red', linestyle='--', alpha=0.7)
            plt.title('Forecast Error Distribution')
            plt.xlabel('Error ($)')
            plt.ylabel('Frequency')
            plt.grid(True, alpha=0.3)
        
        # 4. Zoomed forecast view
        plt.subplot(2, 2, 4)
        if len(self.test) > 0 and len(forecast_values) > 0:
            # Show last 60 days of training and first 60 days of forecast
            recent_points = min(60, len(self.train), len(forecast_values))
            recent_train = self.train[-recent_points:]
            forecast_to_show = forecast_values[:recent_points]
            test_to_show = self.test.values[:recent_points]
            forecast_index_zoom = self.test.index[:recent_points]
            
            plt.plot(recent_train.index, recent_train.values, label='Recent Training', color='blue', linewidth=2)
            plt.plot(forecast_index_zoom, test_to_show, label='Actual', color='green', linewidth=2)
            plt.plot(forecast_index_zoom, forecast_to_show, label='Forecast', color='red', linestyle='--', linewidth=2)
            plt.title('Zoomed Forecast View (Last 60 days)')
            plt.xlabel('Date')
            plt.ylabel('Price ($)')
            plt.legend()
            plt.grid(True, alpha=0.3)
    
        plt.tight_layout()
        plt.savefig('forecast_results.png', dpi=300, bbox_inches='tight')
        plt.show()

def main():
    """
    Main function to run the complete time series forecasting project
    """
    print("TIME SERIES FORECASTING PROJECT")
    print("="*50)
    
    # Initialize forecaster
    forecaster = TimeSeriesForecaster()
    
    # Step 1: Load dataset
    forecaster.load_dataset()
    
    # Step 2: Exploratory Data Analysis
    forecaster.exploratory_data_analysis()
    
    # Step 3: Prepare data (train-test split)
    forecaster.prepare_data(test_size=0.2)
    
    # Store results for comparison
    all_results = {}
    
    # Model 1: Simple ARIMA
    print("\n" + "="*50)
    print("MODEL 1: ARIMA(1,1,1)")
    print("="*50)
    forecaster.build_arima_model(order=(1,1,1))
    forecaster.forecast_values()
    results_arima = forecaster.evaluate_model()
    if results_arima:
        all_results['ARIMA(1,1,1)'] = results_arima
    forecaster.plot_results()
    
    # Model 2: Different ARIMA parameters
    print("\n" + "="*50)
    print("MODEL 2: ARIMA(2,1,2)")
    print("="*50)
    forecaster.build_arima_model(order=(2,1,2))
    forecaster.forecast_values()
    results_arima2 = forecaster.evaluate_model()
    if results_arima2:
        all_results['ARIMA(2,1,2)'] = results_arima2
    forecaster.plot_results()
    
    # Compare models
    print("\n" + "="*50)
    print("MODEL COMPARISON")
    print("="*50)
    if all_results:
        print("Model\t\t\tMAE\t\tRMSE\t\tMAPE")
        print("-" * 60)
        for model_name, metrics in all_results.items():
            print(f"{model_name:<15}\t${metrics['MAE']:.2f}\t\t${metrics['RMSE']:.2f}\t\t{metrics['MAPE']:.2f}%")
        
        # Find best model
        best_model = min(all_results.items(), key=lambda x: x[1]['RMSE'])
        print(f"\nBest Model: {best_model[0]} with RMSE: ${best_model[1]['RMSE']:.2f}")
    
    print("\nProject completed successfully!")
    print("Check generated images: 'eda_plots.png' and 'forecast_results.png'")

if __name__ == "__main__":
    main()