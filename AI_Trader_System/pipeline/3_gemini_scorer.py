import os
import json
import pandas as pd
import random
import google.generativeai as genai

def setup_gemini():
    api_key = os.environ.get("gemini api key")
    if not api_key:
        print("WARNING: GEMINI_API_KEY environment variable not set.")
        print("Running in MOCK mode (generating random scores for testing).")
        return None
    genai.configure(api_key=api_key)
    # Using gemini-pro or gemini-1.5-flash
    model = genai.GenerativeModel('gemini-3-flash')
    return model

def mock_score():
    return random.choice([-1, 0, 1])

def get_scores_from_gemini(model, text):
    prompt = f"""
    You are a financial sentiment analysis AI.
    Analyze the following news headline for a specific stock and assign three scores:
    
    1. Political Score (-1 for negative, 0 neutral, 1 positive). 
       Look for concepts like: tariff, export control, export ban, sanction, congress, senate, white house, president, election, regulation, antitrust, chips act, subsidy, geopolit, trade war, government, national security.
    
    2. Economic Score (-1 for negative, 0 neutral, 1 positive). 
       Look for concepts like: economy, fiscal, monetary, market, finance, merger, acquisition, ipo, revenue, profit, loss, shares, stock, investor, dividend, earnings.
       
    3. Technical Score (-1 for negative, 0 neutral, 1 positive). 
       Look for concepts like: technology, manufacturing, blockchain, node, fab, wafer, cpu, gpu, chip, semiconductor, server, datacenter, ai, artificial intelligence.
    
    Return ONLY a valid JSON object with the keys "political_score", "economic_score", "technical_score" and integer values.
    
    News Text:
    {text}
    """
    
    try:
        response = model.generate_content(prompt)
        # Parse JSON from response
        # Strip markdown code blocks if present
        result_str = response.text.strip().removeprefix('```json').removesuffix('```').strip()
        scores = json.loads(result_str)
        return {
            'political_score': int(scores.get('political_score', 0)),
            'economic_score': int(scores.get('economic_score', 0)),
            'technical_score': int(scores.get('technical_score', 0))
        }
    except Exception as e:
        print(f"Gemini API Error: {e}")
        return {'political_score': 0, 'economic_score': 0, 'technical_score': 0}

def score_news():
    temp_news_path = "AI_Trader_System/data/temp_new_news.csv"
    temp_scores_path = "AI_Trader_System/data/temp_new_scores.csv"
    
    if not os.path.exists(temp_news_path):
        print(f"No news file found at {temp_news_path}. Skipping scoring.")
        return
        
    df_news = pd.read_csv(temp_news_path)
    if df_news.empty:
        print("No news items to score.")
        pd.DataFrame().to_csv(temp_scores_path, index=False)
        return
        
    model = setup_gemini()
    
    scored_data = []
    
    print(f"Scoring {len(df_news)} news items...")
    
    for _, row in df_news.iterrows():
        text = row['combined_news']
        
        if model is None:
            scores = {
                'political_score': mock_score(),
                'economic_score': mock_score(),
                'technical_score': mock_score()
            }
        else:
            scores = get_scores_from_gemini(model, text)
            
        scored_data.append({
            'date': row['date'],
            'ticker': row['ticker'],
            'political_score': scores['political_score'],
            'economic_score': scores['economic_score'],
            'technical_score': scores['technical_score']
        })
        
    df_scores = pd.DataFrame(scored_data)
    df_scores.to_csv(temp_scores_path, index=False)
    print(f"Saved temporary scored news data to {temp_scores_path}")

if __name__ == "__main__":
    score_news()
