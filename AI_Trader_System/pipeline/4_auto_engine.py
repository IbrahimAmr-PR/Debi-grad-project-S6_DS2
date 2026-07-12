import os
import json
import torch
import torch.nn as nn
import joblib
import pandas as pd
import numpy as np

# Suppress pandas FutureWarnings
import warnings
warnings.simplefilter(action='ignore', category=FutureWarning)

from live_feature_engineering import engineer_live_features

# Re-define the LSTM architecture to match the saved weights
class LSTMPredictor(nn.Module):
    def __init__(self, num_features, hidden_size, num_layers, dropout, fc1_size, num_tickers, ticker_embedding_dim, target_type):
        super(LSTMPredictor, self).__init__()
        self.target_type = target_type
        
        # Ticker embedding
        self.ticker_emb = nn.Embedding(num_embeddings=num_tickers, embedding_dim=ticker_embedding_dim)
        
        # LSTM layer
        self.lstm = nn.LSTM(
            input_size=num_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        lstm_out_dim = hidden_size + ticker_embedding_dim
        self.fc1 = nn.Linear(lstm_out_dim, fc1_size)
        self.relu = nn.ReLU()
        self.dropout_layer = nn.Dropout(dropout)
        self.fc2 = nn.Linear(fc1_size, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, ticker_idx):
        ticker_emb_val = self.ticker_emb(ticker_idx).squeeze(1)
        lstm_out, _ = self.lstm(x)
        last_out = lstm_out[:, -1, :]
        combined = torch.cat((last_out, ticker_emb_val), dim=1)
        x = self.fc1(combined)
        x = self.relu(x)
        x = self.dropout_layer(x)
        out = self.fc2(x)
        if self.target_type == "classification":
            return self.sigmoid(out)
        return out

def load_components():
    base_dir = "AI_Trader_System/model_assets"
    
    # Load scalers
    scaler = joblib.load(f"{base_dir}/lstm_stationary_scaler.pkl")
    ticker_enc = joblib.load(f"{base_dir}/ticker_encoder.pkl")
    clip_bounds = joblib.load(f"{base_dir}/lstm_clip_bounds.pkl")
    
    # Load feature list
    with open(f"{base_dir}/lstm_selected_features.json", "r") as f:
        selected_features = json.load(f)["target_next_open_direction"]
        
    # Load model weights
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Build model architecture (matching lstm_config.yaml)
    model = LSTMPredictor(
        num_features=20,
        hidden_size=32,
        num_layers=1,
        dropout=0.3,
        fc1_size=32,
        num_tickers=len(ticker_enc.classes_),
        ticker_embedding_dim=4,
        target_type="classification"
    ).to(device)
    
    model.load_state_dict(torch.load(f"{base_dir}/target_next_open_direction.pth", map_location=device))
    model.eval()
    
    return model, scaler, ticker_enc, clip_bounds, selected_features, device

def update_database():
    db_path = "AI_Trader_System/data/live_raw_database.csv"
    stocks_path = "AI_Trader_System/data/temp_new_stocks.csv"
    scores_path = "AI_Trader_System/data/temp_new_scores.csv"
    
    df_db = pd.read_csv(db_path)
    
    if os.path.exists(stocks_path) and os.path.exists(scores_path):
        df_stocks = pd.read_csv(stocks_path)
        df_scores = pd.read_csv(scores_path)
        
        if not df_stocks.empty and not df_scores.empty:
            # Merge using left to keep stock data even if news is missing
            df_new = pd.merge(df_stocks, df_scores, on=['date', 'ticker'], how='left')
            df_new[['political_score', 'economic_score', 'technical_score']] = df_new[['political_score', 'economic_score', 'technical_score']].fillna(0.5)
            
            if not df_new.empty:
                print(f"Adding {len(df_new)} new fully-scored rows to database.")
                df_db = pd.concat([df_db, df_new], ignore_index=True)
                df_db = df_db.drop_duplicates(subset=['date', 'ticker'], keep='last')
                df_db = df_db.sort_values(['date', 'ticker']).reset_index(drop=True)
                df_db.to_csv(db_path, index=False)
                
                # Cleanup temp files
                os.remove(stocks_path)
                os.remove(scores_path)
                try:
                    os.remove("AI_Trader_System/data/temp_new_news.csv")
                except:
                    pass
    
    return df_db

def run_inference():
    print("="*50)
    print("LIVE PIPELINE ENGINE: LSTM Inference")
    print("="*50)
    
    # 1. Update DB with any new temp files
    df_raw = update_database()
    df_raw['date'] = pd.to_datetime(df_raw['date'], format='mixed')
    
    # We only need the last ~120 days per ticker to comfortably compute 60-day sequences
    # Since rolling max is 20 (bb_std, sma_20d), and weekends reduce trading days, 120 calendar days is safe.
    latest_date = df_raw['date'].max()
    cutoff_date = latest_date - pd.Timedelta(days=120)
    df_raw = df_raw[df_raw['date'] >= cutoff_date].copy()
    
    print(f"Data ready up to: {latest_date.strftime('%Y-%m-%d')}")
    
    # 2. Engineer Features
    print("Engineering live features...")
    processed_parts = []
    import sys
    target_company = sys.argv[1].upper() if len(sys.argv) > 1 else "ALL"
    
    tickers = ["NVDA", "INTC", "AMD"]
    if target_company in tickers:
        tickers = [target_company]
    elif target_company != "ALL":
        print(f"Warning: {target_company} not recognized. Predicting for ALL.")
        
    for t in tickers:
        df_t = df_raw[df_raw['ticker'] == t].sort_values('date').reset_index(drop=True)
        feat_t = engineer_live_features(df_t)
        processed_parts.append(feat_t)
        
    df_feat = pd.concat(processed_parts, ignore_index=True)
    
    # 3. Load Model Components
    model, scaler, ticker_enc, clip_bounds, selected_features, device = load_components()
    
    # 4. Predict for each ticker
    predictions = {}
    
    for t in tickers:
        df_t = df_feat[df_feat['ticker'] == t].sort_values('date').reset_index(drop=True)
        
        # Ensure we have at least 60 days
        seq_len = 60
        if len(df_t) < seq_len:
            print(f"Not enough data for {t}. Need {seq_len}, got {len(df_t)}")
            continue
            
        # Get the sequence (last 60 days)
        # Note: the features are exactly those in selected_features
        seq_data = df_t.tail(seq_len)[selected_features].copy()
        
        # Apply Clipping
        for col in selected_features:
            lower, upper = clip_bounds[col]
            seq_data[col] = seq_data[col].clip(lower=lower, upper=upper)
            
        # Apply Scaling Manually to bypass Sklearn's 80-feature requirement
        # scaler was fit on all features, we only need the 20 selected ones
        feature_idx = [list(scaler.feature_names_in_).index(col) for col in selected_features]
        means = scaler.mean_[feature_idx]
        scales = scaler.scale_[feature_idx]
        
        seq_scaled = (seq_data.values - means) / scales
        
        # Convert to Tensor
        X_tensor = torch.tensor(seq_scaled, dtype=torch.float32).unsqueeze(0).to(device)
        
        # Ticker Encoding
        tid = ticker_enc.transform([t])[0]
        T_tensor = torch.tensor([[tid]], dtype=torch.long).to(device)
        
        # Predict
        with torch.no_grad():
            prob = model(X_tensor, T_tensor).item()
            
        pred_label = "UP (GAP)" if prob > 0.5 else "DOWN (NO GAP)"
        
        ticker_latest_date = df_t['date'].max()
        predictions[t] = {
            "date": ticker_latest_date.strftime('%Y-%m-%d'),
            "prediction": pred_label,
            "confidence": f"{prob*100:.2f}%"
        }
        
    print("\n--- FINAL PREDICTIONS ---")
    print(json.dumps(predictions, indent=2))
    print("-------------------------\n")

if __name__ == "__main__":
    run_inference()
