# 📈 Overnight Direction Prediction for Chip Stocks (DEPI Graduation Project)

![Project Status](https://img.shields.io/badge/Status-Active-success)
![Python](https://img.shields.io/badge/Python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688)
![React](https://img.shields.io/badge/React-Frontend-61DAFB)
![Docker](https://img.shields.io/badge/Docker-Containerized-2496ED)

## 📖 Overview
The **Overnight Direction Prediction for Chip Stocks** is an advanced machine learning-driven algorithmic trading system built for the DEPI (Digital Egypt Pioneers Initiative) Graduation Project. 

It predicts the **Next Open Direction** (Up/Down) for major semiconductor stocks (`NVDA`, `AMD`, `INTC`). Unlike traditional models that rely solely on numerical price data, this system integrates **Real-time News Sentiment Analysis** using Google's Gemini LLM with an advanced **Long Short-Term Memory (LSTM)** neural network.

The neural network utilizes **Per-Ticker Embeddings**, allowing a single model to learn the shared market structure while preserving the unique volatility and behavior profiles of individual stocks.

---

## ✨ Key Features
* **🧠 LLM Sentiment Engine:** Scrapes live financial news and uses Gemini AI to score them across Economic, Political, and Technical dimensions.
* **🧬 Per-Ticker Embeddings:** PyTorch `nn.Embedding` allows the LSTM to personalize predictions for NVDA, AMD, and INTC within a shared global market state.
* **📊 Complex Feature Engineering:** Automatically calculates 20 robust features including Volatility, RSI, Overnight Gaps, Relative Volume, and interaction terms (e.g., Sentiment × RSI).
* **🖥️ Live Dashboard:** A sleek, responsive React/Vite frontend to visualize real-time predictions, market data, and AI confidence levels.
* **🐳 Fully Dockerized:** The entire system (Backend API, Frontend Dashboard, and Automated Cron Jobs) runs seamlessly using Docker Compose.

---

## 🏗️ System Architecture

1. **Data Updater (`1_data_updater.py`):** Fetches the latest OHLCV data from Yahoo Finance.
2. **News Scraper (`2_news_scraper.py`):** Gathers latest news headlines for the target tickers.
3. **Gemini Scorer (`3_gemini_scorer.py`):** Evaluates news headlines and assigns sentiment scores [-1 to 1].
4. **Auto Engine (`4_auto_engine.py`):** Integrates data, applies 60-day rolling window slicing, scales features, and feeds them into the PyTorch LSTM model.
5. **FastAPI Backend:** Serves the predictions and historical data.
6. **React Frontend:** Consumes the API and renders the interactive UI.

---

## 🛠️ Tech Stack
* **Machine Learning:** PyTorch, Scikit-Learn, Pandas, NumPy
* **Backend:** FastAPI, Uvicorn
* **Frontend:** React, Vite, TailwindCSS / Custom CSS
* **LLM API:** Google Gemini API
* **Deployment:** Docker, Docker Compose

---

## 🚀 How to Run Locally

### Prerequisites
* Docker and Docker Compose installed on your machine.
* A Gemini API Key.

### Steps
1. **Clone the repository:**
   ```bash
   git clone https://github.com/IbrahimAmr-PR/Debi-grad-project-S6_DS2.git
   cd Debi-grad-project-S6_DS2
   ```

2. **Set up environment variables:**
   Create a `.env` file in the root directory (where `docker-compose.yml` is located) and add your Gemini API Key:
   ```env
   GEMINI_API_KEY=your_actual_api_key_here
   ```

3. **Run the system using Docker:**
   ```bash
   docker-compose up --build -d
   ```

4. **Access the Application:**
   * **Dashboard:** http://localhost (or http://localhost:80 if port 80 is occupied, check configuration)
   * **API Docs:** http://localhost:8000/docs

---

## 📝 Future Work & Improvements
* Expanding the ticker list (e.g., adding FAANG stocks).
* Incorporating live trading execution via Interactive Brokers or Alpaca API.
* Testing Transformer-based architectures alongside the LSTM.

---
*Built with ❤️ by Ibrahim Amr for the DEPI Data Science Track.*
