from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
import numpy as np
import subprocess
import sys
import json
import os
import math
import threading
import time
from datetime import datetime, timezone, timedelta

app = FastAPI(title="AI Trader System API")

# Allow CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

DB_PATH = "AI_Trader_System/data/live_raw_database.csv"

# ── Shared state for sync status ──────────────────────────
sync_state = {
    "running": False,
    "last_sync": None,
    "last_result": None,
    "auto_enabled": True,
}

# Cairo timezone offset: UTC+2 (no DST in Egypt since 2014)
CAIRO_OFFSET = timedelta(hours=2)
# US Eastern: UTC-4 in summer (EDT), UTC-5 in winter (EST)
# Market closes at 4:00 PM ET → we schedule 30 min after = 4:30 PM ET
# 4:30 PM EDT = 11:30 PM Cairo (summer) — we'll use 23:05 Cairo as safe margin
AUTO_SYNC_HOUR = 23
AUTO_SYNC_MINUTE = 5

# ── Utilities ─────────────────────────────────────────────

def sanitize(val):
    """Replace NaN/Inf with None so JSON serialization never breaks."""
    if val is None:
        return None
    if isinstance(val, float) and (math.isnan(val) or math.isinf(val)):
        return None
    return val

def df_to_clean_records(df, columns):
    """Convert a DataFrame slice to a list of dicts with all NaN/Inf → None."""
    records = df[columns].to_dict(orient="records")
    return [{k: sanitize(v) for k, v in row.items()} for row in records]

def run_full_sync():
    """Execute full_sync directly (imported, not subprocess)."""
    try:
        # Add parent directory to path so we can import full_sync
        parent_dir = os.path.dirname(os.path.dirname(__file__))
        if parent_dir not in sys.path:
            sys.path.insert(0, parent_dir)
        
        # Force reimport to pick up any changes
        import importlib
        import full_sync as fs_module
        importlib.reload(fs_module)
        
        return fs_module.full_sync()
    except Exception as e:
        import traceback
        traceback.print_exc()
        return {"status": "error", "message": str(e)}

def get_cairo_now():
    """Get current time in Cairo timezone."""
    return datetime.now(timezone.utc) + CAIRO_OFFSET

# ── Auto-Scheduler Background Thread ─────────────────────

def auto_sync_worker():
    """Background thread that triggers full sync after market close every weekday."""
    last_sync_date = None
    
    while True:
        try:
            now = get_cairo_now()
            today = now.date()
            weekday = now.weekday()  # 0=Monday ... 6=Sunday
            
            # Only run on weekdays (Mon-Fri) and only once per day
            is_weekday = weekday < 5
            is_sync_time = now.hour == AUTO_SYNC_HOUR and now.minute >= AUTO_SYNC_MINUTE
            already_synced = last_sync_date == today
            
            if (sync_state["auto_enabled"] and is_weekday and 
                is_sync_time and not already_synced and not sync_state["running"]):
                
                print(f"\n[AUTO-SYNC] TRIGGERED at {now.strftime('%Y-%m-%d %H:%M:%S')} Cairo time")
                sync_state["running"] = True
                
                result = run_full_sync()
                
                sync_state["running"] = False
                sync_state["last_sync"] = now.strftime('%Y-%m-%d %H:%M:%S')
                sync_state["last_result"] = result
                last_sync_date = today
                
                print(f"[AUTO-SYNC] COMPLETE: {result.get('message', 'done')}")
            
        except Exception as e:
            print(f"Auto-sync error: {e}")
            sync_state["running"] = False
        
        # Check every 30 seconds
        time.sleep(30)

# Start the background scheduler on app startup
@app.on_event("startup")
def start_scheduler():
    t = threading.Thread(target=auto_sync_worker, daemon=True)
    t.start()
    cairo_now = get_cairo_now()
    print(f"[SCHEDULER] Auto-sync started. Cairo time: {cairo_now.strftime('%H:%M:%S')}")
    print(f"[SCHEDULER] Will auto-sync at {AUTO_SYNC_HOUR}:{AUTO_SYNC_MINUTE:02d} Cairo time on weekdays")

# ── API Endpoints ─────────────────────────────────────────

@app.get("/api/health")
def health_check():
    """Simple health endpoint for frontend connection checks."""
    return {"status": "ok"}

@app.get("/api/sync-status")
def get_sync_status():
    """Returns current sync status for the frontend indicator."""
    cairo_now = get_cairo_now()
    # Is market currently open? (Mon-Fri, 9:30 AM - 4:00 PM ET)
    # In Cairo time (summer): 4:30 PM - 11:00 PM (16:30 - 23:00)
    weekday = cairo_now.weekday()
    hour = cairo_now.hour
    minute = cairo_now.minute
    is_open_hour = (hour == 16 and minute >= 30) or (17 <= hour < 23)
    market_open = weekday < 5 and is_open_hour
    
    return {
        "running": sync_state["running"],
        "last_sync": sync_state["last_sync"],
        "auto_enabled": sync_state["auto_enabled"],
        "market_open": market_open,
        "server_time_cairo": cairo_now.strftime('%Y-%m-%d %H:%M:%S'),
        "next_auto_sync": f"{AUTO_SYNC_HOUR}:{AUTO_SYNC_MINUTE:02d} Cairo" if sync_state["auto_enabled"] else "disabled"
    }

@app.get("/api/market-data/{ticker}")
def get_market_data(ticker: str, days: int = 60):
    """Returns the last N days of OHLCV data for charting."""
    if not os.path.exists(DB_PATH):
        raise HTTPException(status_code=404, detail="Database not found.")
        
    df = pd.read_csv(DB_PATH)
    df_t = df[df['ticker'] == ticker.upper()].sort_values('date').tail(days)
    
    if df_t.empty:
        raise HTTPException(status_code=404, detail=f"No data for ticker {ticker}")
        
    return JSONResponse(content=df_to_clean_records(df_t, ['date', 'open', 'high', 'low', 'close', 'volume']))

@app.get("/api/sentiment-data/{ticker}")
def get_sentiment_data(ticker: str, days: int = 30):
    """Returns the recent sentiment scores for charting."""
    if not os.path.exists(DB_PATH):
        raise HTTPException(status_code=404, detail="Database not found.")
        
    df = pd.read_csv(DB_PATH)
    df_t = df[df['ticker'] == ticker.upper()].sort_values('date').tail(days)
    
    if df_t.empty:
        raise HTTPException(status_code=404, detail=f"No data for ticker {ticker}")
    
    # Send raw scores [-1, 1] to the frontend
    pass
    
    return JSONResponse(content=df_to_clean_records(df_t, ['date', 'political_score', 'economic_score', 'technical_score']))

@app.post("/api/predict/{ticker}")
def predict_stock(ticker: str):
    """Triggers the inference engine and returns the prediction."""
    ticker = ticker.upper()
    if ticker not in ["NVDA", "INTC", "AMD", "ALL"]:
        raise HTTPException(status_code=400, detail="Invalid ticker.")
        
    try:
        result = subprocess.run(
            ["python", "AI_Trader_System/pipeline/4_auto_engine.py", ticker],
            capture_output=True,
            text=True,
            check=True
        )
        
        output_lines = result.stdout.split('\n')
        json_str = ""
        is_json = False
        for line in output_lines:
            if line.strip() == "--- FINAL PREDICTIONS ---":
                is_json = True
                continue
            if line.strip() == "-------------------------":
                is_json = False
                continue
            if is_json:
                json_str += line + "\n"
                
        predictions = json.loads(json_str)
        return {"status": "success", "data": predictions}
        
    except subprocess.CalledProcessError as e:
        print("Subprocess Error:", e.stderr)
        raise HTTPException(status_code=500, detail="Inference engine failed.")
    except json.JSONDecodeError:
        raise HTTPException(status_code=500, detail="Failed to parse prediction output.")

@app.post("/api/full-sync")
def full_sync_endpoint():
    """Runs the FULL pipeline: Data → News → Score → Merge."""
    if sync_state["running"]:
        return {"status": "busy", "message": "A sync is already in progress. Please wait."}
    
    sync_state["running"] = True
    try:
        result = run_full_sync()
        sync_state["last_sync"] = get_cairo_now().strftime('%Y-%m-%d %H:%M:%S')
        sync_state["last_result"] = result
        return result
    finally:
        sync_state["running"] = False

@app.post("/api/refresh-db")
def refresh_database():
    """Runs refresh_db.py to sync latest OHLCV data from Yahoo Finance (quick sync, no sentiment)."""
    try:
        result = subprocess.run(
            ["python", "refresh_db.py"],
            capture_output=True,
            text=True,
            check=True,
            timeout=60
        )
        print(result.stdout)
        lines = [l.strip() for l in result.stdout.strip().split('\n') if l.strip()]
        return {"status": "success", "message": lines[-1] if lines else "Done", "log": result.stdout}
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Database refresh timed out (60s).")
    except subprocess.CalledProcessError as e:
        print("Refresh Error:", e.stderr)
        raise HTTPException(status_code=500, detail=f"Database refresh failed: {e.stderr[:200]}")
