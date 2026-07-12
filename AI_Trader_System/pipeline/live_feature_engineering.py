import numpy as np
import pandas as pd

def compute_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    # Replace inf with large number, handle division by zero
    rs = rs.replace([np.inf, -np.inf], 100).fillna(0)
    return 100 - (100 / (1 + rs))

def engineer_live_features(df):
    """
    Computes ONLY the 20 features needed for target_next_open_direction.
    df should be a DataFrame for a SINGLE ticker, sorted by date.
    """
    df = df.copy()
    
    # Base columns expected: date, open, high, low, close, volume, 
    # political_score, economic_score, technical_score
    
    # 1. Date Features
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    df['month'] = df['date'].dt.month
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    # 2. Basic Price Derived
    df['close_lag1'] = df['close'].shift(1)
    df['overnight_gap'] = (df['open'] - df['close_lag1']) / df['close_lag1']
    df['overnight_gap'] = df['overnight_gap'].fillna(0)
    
    # 3. Complex Price Derived (Volatility, RSI, BB, Rel Vol)
    df['daily_return'] = df['close'].pct_change()
    df['volatility_5d'] = df['daily_return'].rolling(window=5).std().fillna(0)
    
    df['rsi'] = compute_rsi(df['close'], 14).fillna(50)
    
    df['volume_sma_20d'] = df['volume'].rolling(window=20).mean()
    df['relative_volume'] = (df['volume'] / df['volume_sma_20d']).replace([np.inf, -np.inf], 1).fillna(1)
    
    # Bollinger Bands Std
    df['bb_std'] = df['close'].rolling(window=20).std().fillna(0)
    
    # 4. News Features (Lags, Rolls, Stds, Abs)
    for col in ['political_score', 'economic_score', 'technical_score']:
        df[f'{col}_lag1'] = df[col].shift(1).fillna(0)
        df[f'{col}_roll3d'] = df[col].rolling(window=3).mean().fillna(0)
        df[f'{col}_roll7d'] = df[col].rolling(window=7).mean().fillna(0)
        df[f'{col}_std7d'] = df[col].rolling(window=7).std().fillna(0)
        df[f'{col}_abs'] = df[col].abs()
        df[f'{col}_shock'] = df[col] - df[f'{col}_roll3d']
    
    # 5. Interaction Features
    df['technical_score_x_volatility'] = df['technical_score'] * df['volatility_5d']
    df['political_score_x_rsi'] = df['political_score'] * df['rsi']
    
    # The final 20 features list
    selected_features = [
        "day_of_week_cos", "day_of_week_sin", "economic_score_lag1", 
        "political_score", "technical_score_std7d", "economic_score_abs", 
        "technical_score_x_volatility", "economic_score_std7d", 
        "technical_score_shock", "political_score_roll7d", "month_cos", 
        "technical_score_roll3d", "relative_volume", "technical_score_lag1", 
        "bb_std", "political_score_lag1", "overnight_gap", "political_score_std7d", 
        "political_score_x_rsi", "political_score_roll3d"
    ]
    
    # Return dataframe with date, ticker, and the 20 features
    final_cols = ['date', 'ticker'] + selected_features
    
    # Fill any remaining NaNs (from rolling windows at the start of the series) with 0
    df = df.fillna(0)
    
    return df[final_cols]
