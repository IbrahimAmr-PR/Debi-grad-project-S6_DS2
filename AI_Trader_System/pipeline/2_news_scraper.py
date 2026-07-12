import os
import pandas as pd
import yfinance as yf
from datetime import datetime

def scrape_recent_news():
    temp_stocks_path = "AI_Trader_System/data/temp_new_stocks.csv"
    temp_news_path = "AI_Trader_System/data/temp_new_news.csv"
    
    if not os.path.exists(temp_stocks_path):
        print(f"No new stock data found at {temp_stocks_path}. Skipping news scraping.")
        return
        
    df_stocks = pd.read_csv(temp_stocks_path)
    if df_stocks.empty:
        print("No new stock dates to fetch news for.")
        pd.DataFrame().to_csv(temp_news_path, index=False)
        return
        
    tickers = df_stocks['ticker'].unique()
    target_dates = pd.to_datetime(df_stocks['date']).dt.date.unique()
    
    print(f"Fetching news for {tickers} for dates: {target_dates}")
    
    news_data = []
    
    for ticker in tickers:
        stock = yf.Ticker(ticker)
        try:
            news_items = stock.news
        except Exception as e:
            print(f"Error fetching news for {ticker}: {e}")
            continue
            
        for item in news_items:
            content = item.get('content', {})
            if not content:
                continue
                
            pub_date_str = content.get('pubDate')
            if not pub_date_str:
                continue
                
            # Parse ISO date string (e.g., '2026-07-08T12:00:00Z')
            pub_date = pd.to_datetime(pub_date_str).date()
            
            # We only care about news that matches our missing stock dates
            if pub_date in target_dates:
                news_data.append({
                    'date': pub_date.strftime('%Y-%m-%d'),
                    'ticker': ticker,
                    'title': content.get('title', ''),
                    'publisher': content.get('provider', {}).get('displayName', '')
                })
                
    df_news = pd.DataFrame(news_data)
    
    # We might have multiple news items per day per ticker. 
    # Let's aggregate them into one text block per day per ticker
    if not df_news.empty:
        df_news = df_news.groupby(['date', 'ticker'])['title'].apply(lambda x: ' | '.join(x)).reset_index()
        df_news.rename(columns={'title': 'combined_news'}, inplace=True)
        print(f"Successfully aggregated news for {len(df_news)} ticker-days.")
    else:
        print("No matching news found for the specific target dates.")
        
    df_news.to_csv(temp_news_path, index=False)
    print(f"Saved temporary news data to {temp_news_path}")

if __name__ == "__main__":
    scrape_recent_news()
