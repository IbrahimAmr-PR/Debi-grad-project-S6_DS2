import os
import yaml
import json
import joblib
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.preprocessing import StandardScaler, LabelEncoder

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')

os.makedirs(DATA_DIR, exist_ok=True)

def temporal_split(df, test_frac, val_frac):
    n = len(df)
    test_start = int(n * (1 - test_frac))
    val_start = int(n * (1 - test_frac - val_frac))
    return df.iloc[:val_start].copy(), df.iloc[val_start:test_start].copy(), df.iloc[test_start:].copy()

def main():
    print("="*60)
    print("PROFESSIONAL LSTM PREPROCESSING PIPELINE")
    print("="*60)
    
    with open(os.path.join(SCRIPT_DIR, 'lstm_config.yaml'), 'r') as f:
        cfg = yaml.safe_load(f)

    df = pd.read_csv(os.path.join(PROJECT_ROOT, 'data/processed/features_dataset.csv'), parse_dates=['date'])
    df = df.sort_values(['date', 'ticker']).reset_index(drop=True)
    
    # 1. Target Definitions
    if 'target_next_open_return' not in df.columns and 'target_next_open' in df.columns:
        df['target_next_open_return'] = (df['target_next_open'] - df['close']) / df['close']
        
    df['target_next_open_direction'] = (df['target_next_open_return'] > 0).astype(int)
        
    TARGETS = ['target_direction', 'target_next_open_return', 'target_return', 'target_5d_direction', 'target_next_open_direction', 'target_next_intraday_return', 'target_next_intraday_direction']
    CLASSIFICATION_TARGETS = ['target_direction', 'target_5d_direction', 'target_next_open_direction', 'target_next_intraday_direction']
    
    # 1.5 Date Column Preprocessing (Cyclical & Label Encoding)
    print("Extracting temporal features from the date column...")
    df['day_of_week'] = df['date'].dt.dayofweek
    df['day_of_month'] = df['date'].dt.day
    df['month'] = df['date'].dt.month
    df['year'] = df['date'].dt.year
    
    # Label Encoding for Ticker and Year
    ticker_enc = LabelEncoder()
    year_enc = LabelEncoder()
    
    df['ticker_encoded'] = ticker_enc.fit_transform(df['ticker'])
    df['year_encoded'] = year_enc.fit_transform(df['year'])
    
    joblib.dump(ticker_enc, os.path.join(DATA_DIR, 'ticker_encoder.pkl'))
    joblib.dump(year_enc, os.path.join(DATA_DIR, 'year_encoder.pkl'))
    print("Applied Label Encoding to Ticker and Year.")
    
    # Sine/Cosine transformations to preserve cyclical nature
    df['day_of_week_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7.0)
    df['day_of_week_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7.0)
    
    df['day_of_month_sin'] = np.sin(2 * np.pi * df['day_of_month'] / 31.0)
    df['day_of_month_cos'] = np.cos(2 * np.pi * df['day_of_month'] / 31.0)
    
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12.0)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12.0)
    
    # Drop the raw unscaled temporal columns so they don't mess up the continuous features
    df = df.drop(columns=['day_of_week', 'day_of_month', 'month', 'year'], errors='ignore')
    
    # Drop old One-Hot Encoded ticker columns (if any) to keep only Label Encoding
    one_hot_cols = [c for c in df.columns if c.startswith('ticker_') and c != 'ticker_encoded']
    df = df.drop(columns=one_hot_cols, errors='ignore')
    
    # Exclude targets, identifiers, and categoricals from standard scaling
    non_features = [
        "date", "ticker", "ticker_encoded", "year_encoded", "target_return", "target_oc_diff", "target_hl_avg",
        "target_next_open", "target_next_open_return", "target_direction",
        "target_next_open_direction", "target_2d_return", "target_2d_direction",
        "target_3d_return", "target_3d_direction", "target_5d_return", "target_5d_direction",
        "target_next_intraday_return", "target_next_intraday_direction"
    ]
    
    # --- ADD NEW TARGET: NEXT INTRADAY RETURN ---
    print("Computing Next Intraday target (Close_tomorrow - Open_tomorrow) / Open_tomorrow ...")
    df = df.sort_values(['ticker', 'date']).reset_index(drop=True)
    df['open_tomorrow'] = df.groupby('ticker')['open'].shift(-1)
    df['close_tomorrow'] = df.groupby('ticker')['close'].shift(-1)
    df['target_next_intraday_return'] = (df['close_tomorrow'] - df['open_tomorrow']) / df['open_tomorrow']
    df['target_next_intraday_direction'] = (df['target_next_intraday_return'] > 0).astype(int)
    
    # Clean up temp columns
    df.drop(['open_tomorrow', 'close_tomorrow'], axis=1, inplace=True)
    
    # 2. Extract Stationary Features
    stationary_features = []
    for c in df.columns:
        if c in non_features or not pd.api.types.is_numeric_dtype(df[c]):
            continue
        
        is_absolute = False
        if c in ['open', 'high', 'low', 'close', 'volume']:
            is_absolute = True
        elif 'sma_' in c and 'price_to_sma' not in c and 'volume_sma' not in c:
            is_absolute = True
        elif 'ema_' in c and 'price_to_ema' not in c:
            is_absolute = True
        elif 'bb_upper' in c or 'bb_lower' in c or 'bb_middle' in c:
            is_absolute = True
            
        if not is_absolute:
            stationary_features.append(c)
            
    print(f"Initial stationary features identified: {len(stationary_features)}")
    
    # 5. Temporal Train/Val/Test Split
    print("Performing Temporal Train/Val/Test split...")
    df_sorted = df.sort_values('date').reset_index(drop=True)
    
    n = len(df_sorted)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    
    train = df_sorted.iloc[:train_end].copy()
    val = df_sorted.iloc[train_end:val_end].copy()
    test = df_sorted.iloc[val_end:].copy()
    
    # 4. Handle NaNs (Logical Imputation on Train only to avoid leakage)
    print("Performing logical NaN Imputation (forward fill then mean fill)...")
    
    # Forward fill safe features
    train = train.ffill()
    val = val.ffill()
    test = test.ffill()
    
    # Mean fill remaining based on TRAIN mean
    means = train[stationary_features].mean()
    
    train[stationary_features] = train[stationary_features].fillna(means).fillna(0)
    val[stationary_features] = val[stationary_features].fillna(means).fillna(0)
    test[stationary_features] = test[stationary_features].fillna(means).fillna(0)
    
    # 5. Winsorization (Clipping Outliers) based ONLY on train data
    print("Applying Winsorization (capping at 1% and 99% percentiles)...")
    clip_bounds = {}
    for col in stationary_features:
        lower = train[col].quantile(0.01)
        upper = train[col].quantile(0.99)
        clip_bounds[col] = (lower, upper)
        
        train[col] = train[col].clip(lower=lower, upper=upper)
        val[col] = val[col].clip(lower=lower, upper=upper)
        test[col] = test[col].clip(lower=lower, upper=upper)
    
    joblib.dump(clip_bounds, os.path.join(DATA_DIR, 'lstm_clip_bounds.pkl'))
    
    # 6. Drop Collinear Features (before selecting top features)
    print("Dropping Collinear features (threshold > 0.8)...")
    corr_matrix = train[stationary_features].corr().abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    to_drop = [column for column in upper.columns if any(upper[column] > 0.80)]
    print(f"Dropped {len(to_drop)} highly correlated features: {to_drop}")
    
    independent_features = [f for f in stationary_features if f not in to_drop]
    print(f"Remaining independent features: {len(independent_features)}")
    
    # 7. Standard Scaling
    print("Applying StandardScaler...")
    scaler = StandardScaler()
    train[independent_features] = scaler.fit_transform(train[independent_features])
    val[independent_features] = scaler.transform(val[independent_features])
    test[independent_features] = scaler.transform(test[independent_features])
    joblib.dump(scaler, os.path.join(DATA_DIR, 'lstm_stationary_scaler.pkl'))
    
    # 8. Feature Selection via XGBoost on TRAIN split
    selected_features_dict = {}
    for target in TARGETS:
        print(f"Selecting top 20 features for {target}...")
        
        target_type = "classification" if target in CLASSIFICATION_TARGETS else "regression"
        
        if target_type == "classification":
            model = xgb.XGBClassifier(n_estimators=100, max_depth=3, random_state=42, n_jobs=-1)
        else:
            model = xgb.XGBRegressor(n_estimators=100, max_depth=3, random_state=42, n_jobs=-1)
            
        model.fit(train[independent_features], train[target])
        
        importances = pd.Series(model.feature_importances_, index=independent_features)
        
        # Take top 20
        selected_features = importances.sort_values(ascending=False).head(20).index.tolist()
        selected_features_dict[target] = selected_features
        
    with open(os.path.join(DATA_DIR, 'lstm_selected_features.json'), 'w') as f:
        json.dump(selected_features_dict, f, indent=2)
        
    # 9. Save preprocessed data
    cols_to_save = ['date', 'ticker', 'ticker_encoded', 'year_encoded', 'open', 'high', 'low', 'close'] + independent_features + TARGETS
    
    train[cols_to_save].to_csv(os.path.join(DATA_DIR, 'train_lstm.csv'), index=False)
    val[cols_to_save].to_csv(os.path.join(DATA_DIR, 'val_lstm.csv'), index=False)
    test[cols_to_save].to_csv(os.path.join(DATA_DIR, 'test_lstm.csv'), index=False)
    
    print("="*60)
    print("PREPROCESSING COMPLETED. Data saved to lstm_workspace/data/")
    print("="*60)

if __name__ == '__main__':
    main()
