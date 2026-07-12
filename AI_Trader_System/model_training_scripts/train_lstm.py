import os
import yaml
import json
import time
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import mean_absolute_error, accuracy_score

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, 'data')
MODELS_DIR = os.path.join(SCRIPT_DIR, 'models')

os.makedirs(MODELS_DIR, exist_ok=True)

def directional_accuracy(y_true, y_pred):
    true_dir = (y_true > 0).astype(int)
    pred_dir = (y_pred > 0).astype(int)
    return accuracy_score(true_dir, pred_dir)

class LSTMModel(nn.Module):
    def __init__(self, n_features, n_tickers, target_type, cfg):
        super(LSTMModel, self).__init__()
        self.target_type = target_type
        self.ticker_emb = nn.Embedding(n_tickers, cfg['model']['ticker_embedding_dim'])
        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=cfg['model']['hidden_size'],
            num_layers=cfg['model']['num_layers'],
            batch_first=True,
            dropout=cfg['model']['dropout']
        )
        self.fc1 = nn.Linear(cfg['model']['hidden_size'] + cfg['model']['ticker_embedding_dim'], cfg['model']['fc1_size'])
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(cfg['model']['dropout'])
        self.fc2 = nn.Linear(cfg['model']['fc1_size'], 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, seq, ticker):
        seq = self.dropout(seq)
        emb = self.ticker_emb(ticker).squeeze(1)
        lstm_out, _ = self.lstm(seq)
        lstm_out = lstm_out[:, -1, :]
        lstm_out = self.dropout(lstm_out)
        x = torch.cat([lstm_out, emb], dim=1)
        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        out = self.fc2(x)
        if self.target_type == "classification":
            return self.sigmoid(out)
        return out

def create_sequences(df, feature_cols, target, ticker_map, seq_len):
    X_seq, X_ticker, Y = [], [], []
    for ticker in df["ticker"].unique():
        df_t = df[df["ticker"] == ticker].sort_values("date").reset_index(drop=True)
        data = df_t[feature_cols].values
        targets = df_t[target].values
        tid = ticker_map[ticker]
        for i in range(seq_len - 1, len(df_t)):
            if np.isnan(targets[i]):
                continue
            X_seq.append(data[i - seq_len + 1:i + 1])
            X_ticker.append([tid])
            Y.append([targets[i]])
            
    # Handle empty lists gracefully
    if not X_seq:
        return torch.empty(0, seq_len, len(feature_cols)), torch.empty(0, 1, dtype=torch.long), torch.empty(0, 1)
        
    return (
        torch.tensor(np.array(X_seq), dtype=torch.float32), 
        torch.tensor(np.array(X_ticker), dtype=torch.long), 
        torch.tensor(np.array(Y), dtype=torch.float32)
    )

def main():
    print("="*60)
    print("LSTM TRAINING PIPELINE")
    print("="*60)
    
    with open(os.path.join(SCRIPT_DIR, 'lstm_config.yaml'), 'r') as f:
        cfg = yaml.safe_load(f)

    print("Loading clean datasets...")
    train = pd.read_csv(os.path.join(DATA_DIR, 'train_lstm.csv'), parse_dates=['date'])
    val = pd.read_csv(os.path.join(DATA_DIR, 'val_lstm.csv'), parse_dates=['date'])
    test = pd.read_csv(os.path.join(DATA_DIR, 'test_lstm.csv'), parse_dates=['date'])
    
    with open(os.path.join(DATA_DIR, 'lstm_selected_features.json'), 'r') as f:
        selected_features_dict = json.load(f)
        
    TARGETS = ['target_next_open_direction', 'target_next_intraday_direction']
    CLASSIFICATION_TARGETS = ['target_direction', 'target_5d_direction', 'target_next_open_direction', 'target_next_intraday_direction']
    
    tickers = sorted(train["ticker"].unique())
    ticker_map = {t: i for i, t in enumerate(tickers)}
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    for target in TARGETS:
        print("\n" + "="*50)
        print(f"TRAINING LSTM FOR TARGET: {target}")
        print("="*50)
        
        target_type = "classification" if target in CLASSIFICATION_TARGETS else "regression"
        
        selected_features = selected_features_dict[target]
        print(f"Using {len(selected_features)} carefully selected features.")
        
        seq_len = cfg['data']['sequence_length']
        print(f"Building sequences of length {seq_len}...")
        X_train_seq, X_train_tk, y_train = create_sequences(train, selected_features, target, ticker_map, seq_len)
        X_val_seq, X_val_tk, y_val = create_sequences(val, selected_features, target, ticker_map, seq_len)
        X_test_seq, X_test_tk, y_test = create_sequences(test, selected_features, target, ticker_map, seq_len)
        
        train_ds = TensorDataset(X_train_seq, X_train_tk, y_train)
        val_ds = TensorDataset(X_val_seq, X_val_tk, y_val)
        
        batch_size = cfg['training']['batch_size']
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        
        model = LSTMModel(len(selected_features), len(tickers), target_type, cfg).to(device)
        criterion = nn.BCELoss() if target_type == "classification" else nn.MSELoss()
        
        weight_decay = cfg['training'].get('weight_decay', 0.0)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg['training']['learning_rate'], weight_decay=weight_decay)
        
        best_val_loss = float('inf')
        patience = cfg['training']['patience']
        patience_counter = 0
        model_save_path = os.path.join(MODELS_DIR, f'{target}.pth')
        
        print(f"Starting training for {cfg['training']['epochs']} epochs...")
        start_time = time.time()
        for epoch in range(cfg['training']['epochs']):
            model.train()
            for seqs, tks, ys in train_loader:
                seqs, tks, ys = seqs.to(device), tks.to(device), ys.to(device)
                optimizer.zero_grad()
                out = model(seqs, tks)
                loss = criterion(out, ys)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for seqs, tks, ys in val_loader:
                    seqs, tks, ys = seqs.to(device), tks.to(device), ys.to(device)
                    out = model(seqs, tks)
                    val_loss += criterion(out, ys).item()
            if len(val_loader) > 0:
                val_loss /= len(val_loader)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(model.state_dict(), model_save_path)
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"Early stopping at epoch {epoch}")
                    break
        
        print(f"Training took {time.time() - start_time:.1f} seconds")
        
        # Evaluation
        model.load_state_dict(torch.load(model_save_path, weights_only=True))
        model.eval()
        with torch.no_grad():
            y_pred = model(X_test_seq.to(device), X_test_tk.to(device)).cpu().numpy().flatten()
        y_test_np = y_test.numpy().flatten()
        
        meta = {
            'target': target,
            'model_type': 'LSTM',
            'features': selected_features,
            'sequence_length': seq_len,
            'metrics': {}
        }
        
        if target_type == "classification":
            y_pred_binary = (y_pred > 0.5).astype(int)
            acc = accuracy_score(y_test_np, y_pred_binary)
            baseline = max(np.mean(y_test_np == 1), np.mean(y_test_np == 0))
            print(f"Test Accuracy: {acc:.4f} (Baseline: {baseline:.4f})")
            meta['metrics']['accuracy'] = float(acc)
            meta['metrics']['baseline'] = float(baseline)
        else:
            mae = mean_absolute_error(y_test_np, y_pred)
            dir_acc = directional_accuracy(y_test_np, y_pred)
            baseline_mae = mean_absolute_error(y_test_np, np.zeros(len(y_test_np)))
            print(f"Test MAE: {mae:.6f} (Baseline: {baseline_mae:.6f})")
            print(f"Test Directional Acc: {dir_acc:.4f}")
            meta['metrics']['mae'] = float(mae)
            meta['metrics']['baseline_mae'] = float(baseline_mae)
            meta['metrics']['directional_accuracy'] = float(dir_acc)
            
        with open(os.path.join(MODELS_DIR, f'{target}_metadata.json'), 'w') as f:
            json.dump(meta, f, indent=2)

if __name__ == '__main__':
    main()
