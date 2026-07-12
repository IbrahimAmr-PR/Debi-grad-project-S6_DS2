import { useState, useEffect, useMemo, useRef, useCallback } from 'react';
import axios from 'axios';
import {
  AreaChart, Area, LineChart, Line, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer, Brush
} from 'recharts';
import {
  Activity, TrendingUp, TrendingDown, Newspaper, Calendar, RefreshCw,
  BarChart2, ShieldCheck, DollarSign, Wifi, WifiOff, Zap, DatabaseZap, Clock
} from 'lucide-react';

const API = 'http://localhost:8000/api';

/* ── Gauge SVG Component ──────────────────────────────── */
function Gauge({ value = 0, label = 'Score' }) {
  const r = 38;
  const circ = 2 * Math.PI * r;
  const clamped = Math.max(0, Math.min(100, value));
  const offset = circ - (clamped / 100) * circ;
  return (
    <div className="gauge-ring">
      <svg width="90" height="90" viewBox="0 0 90 90">
        <circle cx="45" cy="45" r={r} className="bg" />
        <circle cx="45" cy="45" r={r} className="fg"
          strokeDasharray={circ} strokeDashoffset={offset} />
      </svg>
      <div className="gauge-center">
        <span className="gauge-percent">{clamped.toFixed(0)}%</span>
        <span className="gauge-label-sm">{label}</span>
      </div>
    </div>
  );
}

/* ── Main App ─────────────────────────────────────────── */
export default function App() {
  const [ticker, setTicker]             = useState('NVDA');
  const [selectedDate, setSelectedDate] = useState('');
  const [rawMarket, setRawMarket]       = useState([]);
  const [rawSentiment, setRawSentiment] = useState([]);
  const [prediction, setPrediction]     = useState(null);
  const [loading, setLoading]           = useState(false);
  const [refreshing, setRefreshing]     = useState(false);
  const [syncStatus, setSyncStatus]     = useState(null);
  const [isLive, setIsLive]             = useState(true);
  const [connected, setConnected]       = useState(true);

  const tickerRef = useRef(ticker);
  useEffect(() => { tickerRef.current = ticker; }, [ticker]);

  /* ── Data Fetcher ─────────────────────────────────── */
  const fetchData = useCallback(async (t, initDate = true) => {
    try {
      const [mRes, sRes] = await Promise.all([
        axios.get(`${API}/market-data/${t}?days=120`, { timeout: 5000 }),
        axios.get(`${API}/sentiment-data/${t}?days=120`, { timeout: 5000 })
      ]);
      setRawMarket(mRes.data || []);
      setRawSentiment(sRes.data || []);
      setConnected(true);
      if (initDate && mRes.data.length > 0)
        setSelectedDate(mRes.data[mRes.data.length - 1].date);
    } catch {
      setConnected(false);
    }
  }, []);

  /* ── Initial load + live polling ──────────────────── */
  useEffect(() => {
    fetchData(ticker);
    setPrediction(null);
    const id = setInterval(() => {
      if (isLive) fetchData(tickerRef.current, false);
    }, 10_000);
    return () => clearInterval(id);
  }, [ticker, isLive, fetchData]);

  /* ── Sync Status Poller ──────────────────────────── */
  useEffect(() => {
    const poll = async () => {
      try {
        const res = await axios.get(`${API}/sync-status`, { timeout: 3000 });
        setSyncStatus(res.data);
        // If auto-sync just finished, refresh charts
        if (res.data?.running === false && syncStatus?.running === true) {
          fetchData(ticker);
        }
      } catch { /* ignore */ }
    };
    poll();
    const id = setInterval(poll, 15_000);
    return () => clearInterval(id);
  }, []);

  /* ── Full Sync (Data + News + Sentiment) ─────────── */
  const handleRefresh = async () => {
    setRefreshing(true);
    try {
      const res = await axios.post(`${API}/full-sync`, null, { timeout: 300000 });
      if (res.data?.status === 'success' || res.data?.status === 'partial') {
        await fetchData(ticker);
      } else if (res.data?.status === 'busy') {
        alert('A sync is already in progress. Please wait.');
      }
    } catch {
      alert('Full sync failed — check your internet connection.');
    }
    setRefreshing(false);
  };

  /* ── Predict ──────────────────────────────────────── */
  const handlePredict = async () => {
    setLoading(true);
    try {
      const res = await axios.post(`${API}/predict/${ticker}`, null, { timeout: 60000 });
      if (res.data?.status === 'success') setPrediction(res.data.data[ticker]);
    } catch {
      alert('Prediction failed — make sure the backend is running.');
    }
    setLoading(false);
  };

  /* ── Filtered data ────────────────────────────────── */
  const marketData    = useMemo(() => selectedDate ? rawMarket.filter(d => d.date <= selectedDate) : rawMarket,    [rawMarket, selectedDate]);
  const sentimentData = useMemo(() => selectedDate ? rawSentiment.filter(d => d.date <= selectedDate) : rawSentiment, [rawSentiment, selectedDate]);

  /* ── KPIs ─────────────────────────────────────────── */
  const latest  = marketData[marketData.length - 1] || {};
  const prev    = marketData[marketData.length - 2] || {};

  // Find the last sentiment row that has REAL data (not 0.5 placeholders or null/NaN rows)
  const latestS = useMemo(() => {
    if (!sentimentData.length) return {};
    for (let i = sentimentData.length - 1; i >= 0; i--) {
      const r = sentimentData[i];
      const p = r.political_score;
      const e = r.economic_score;
      const t = r.technical_score;
      // Skip if ALL are null (NaN rows from DB)
      if (p == null && e == null && t == null) continue;
      // Skip if all are exactly 0.5 (placeholder from refresh_db)
      if (p === 0.5 && e === 0.5 && t === 0.5) continue;
      // This row has real data
      return r;
    }
    // Fallback: last row
    return sentimentData[sentimentData.length - 1];
  }, [sentimentData]);


  const priceChange = latest.close && prev.close ? ((latest.close - prev.close) / prev.close * 100) : 0;
  const dayHigh     = latest.high || 0;
  const dayLow      = latest.low  || 0;
  const volume      = latest.volume || 0;

  // Map scores from [-1, 1] to [0, 1] for percentage display
  const mapScore = v => ((v ?? 0) + 1) / 2;
  const avgSent = (mapScore(latestS.economic_score) + mapScore(latestS.political_score) + mapScore(latestS.technical_score)) / 3 * 100;

  /* ── Custom Tooltip ───────────────────────────────── */
  const ChartTooltip = ({ active, payload, label }) => {
    if (!active || !payload?.length) return null;
    return (
      <div style={{ background: '#0d2225', border: '1px solid #153336', borderRadius: 10, padding: '0.6rem 0.9rem', fontSize: '0.82rem' }}>
        <div style={{ color: '#93b4b7', marginBottom: 4 }}>{label}</div>
        {payload.map((p, i) => (
          <div key={i} style={{ color: p.color, display: 'flex', justifyContent: 'space-between', gap: 16 }}>
            <span>{p.name || p.dataKey}</span>
            <strong>{typeof p.value === 'number' ? p.value.toFixed(2) : '—'}</strong>
          </div>
        ))}
      </div>
    );
  };

  /* ── Render ────────────────────────────────────────── */
  return (
    <div className="dashboard">

      {/* ───── Top Bar ───── */}
      <header className="topbar">
        <div className="topbar-brand">
          <Zap size={22} color="#00e5a8" />
          <h1>QUANT TRADER AI</h1>
        </div>
        <div className="topbar-controls">
          <button
            className={`status-pill ${!connected ? 'offline' : isLive ? 'live' : 'paused'}`}
            onClick={() => connected ? setIsLive(!isLive) : fetchData(ticker)}
            title={!connected ? 'Click to reconnect' : 'Toggle live stream'}
          >
            <span className={`dot ${connected && isLive ? 'pulse' : ''}`} />
            {connected && isLive && <RefreshCw size={13} className="spin" />}
            {!connected ? 'OFFLINE' : isLive ? 'LIVE' : 'PAUSED'}
          </button>

          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <Calendar size={16} color="#93b4b7" />
            <input type="date" className="topbar-input" value={selectedDate}
              onChange={e => { setSelectedDate(e.target.value); setIsLive(false); }} />
          </div>

          <select className="topbar-input" value={ticker} onChange={e => setTicker(e.target.value)}>
            <option value="NVDA">NVDA — Nvidia</option>
            <option value="INTC">INTC — Intel</option>
            <option value="AMD">AMD</option>
          </select>
        </div>
      </header>

      {/* ───── KPI Strip ───── */}
      <section className="kpi-strip">
        <div className="kpi">
          <div className="kpi-label">Close Price</div>
          <div className="kpi-number">${latest.close ? latest.close.toFixed(2) : '—'}</div>
          <div className="kpi-sub">{latest.date || '—'}</div>
        </div>
        <div className="kpi">
          <div className="kpi-label">Change %</div>
          <div className="kpi-number" style={{ color: priceChange >= 0 ? '#00e5a8' : '#ff4757' }}>
            {priceChange >= 0 ? '+' : ''}{priceChange.toFixed(2)}%
          </div>
          <div className="kpi-sub">vs previous day</div>
        </div>
        <div className="kpi">
          <div className="kpi-label">Day High</div>
          <div className="kpi-number">${dayHigh ? dayHigh.toFixed(2) : '—'}</div>
          <div className="kpi-sub">Intraday max</div>
        </div>
        <div className="kpi">
          <div className="kpi-label">Day Low</div>
          <div className="kpi-number">${dayLow ? dayLow.toFixed(2) : '—'}</div>
          <div className="kpi-sub">Intraday min</div>
        </div>
        <div className="kpi">
          <div className="kpi-label">Volume</div>
          <div className="kpi-number">{volume ? (volume / 1e6).toFixed(1) + 'M' : '—'}</div>
          <div className="kpi-sub">Shares traded</div>
        </div>
        <div className="kpi">
          <div className="kpi-label">AI Sentiment</div>
          <div className="kpi-number" style={{ color: avgSent > 50 ? '#00e5a8' : '#ffa502' }}>
            {avgSent != null && !isNaN(avgSent) ? avgSent.toFixed(1) + '%' : '—'}
          </div>
          <div className="kpi-sub">
            {latestS.date ? `Data: ${latestS.date}` : 'Aggregate score'}
          </div>
        </div>

      </section>

      {/* ───── Charts Grid ───── */}
      <section className="main-grid">

        {/* Left — Price Area Chart */}
        <div className="card">
          <div className="card-header">
            <span className="card-title">
              <TrendingUp size={18} color="#00e5a8" /> Market Trajectory
            </span>
            <span className="card-badge">{marketData.length} DAYS</span>
          </div>
          <div className="chart-main">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={marketData}>
                <defs>
                  <linearGradient id="gClose" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="0%"   stopColor="#00e5a8" stopOpacity={0.45} />
                    <stop offset="100%" stopColor="#00e5a8" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" vertical={false} />
                <XAxis dataKey="date" stroke="#5a7f82" tick={{ fontSize: 11 }} />
                <YAxis stroke="#5a7f82" domain={['auto', 'auto']} tick={{ fontSize: 11 }} />
                <Tooltip content={<ChartTooltip />} />
                <Area type="monotone" dataKey="close" name="Close"
                  stroke="#00e5a8" strokeWidth={2.5}
                  fillOpacity={1} fill="url(#gClose)" isAnimationActive={false} />
                <Brush dataKey="date" height={28} stroke="#5a7f82" fill="#081617" />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </div>

        {/* Right — Stacked Side Panels */}
        <div className="side-stack">

          {/* Sentiment Line Chart */}
          <div className="card">
            <div className="card-header">
              <span className="card-title">
                <Newspaper size={18} color="#00e5a8" /> Sentiment Analysis
              </span>
            </div>
            <div className="chart-side">
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={sentimentData}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.04)" />
                  <XAxis dataKey="date" hide />
                  <YAxis stroke="#5a7f82" domain={[-1, 1]} tick={{ fontSize: 10 }} />
                  <Tooltip content={<ChartTooltip />} />
                  <Legend iconType="circle" wrapperStyle={{ fontSize: '0.72rem' }} />
                  <Line type="monotone" dataKey="political_score"  name="Political"  stroke="#ff4757" strokeWidth={2} dot={false} isAnimationActive={false} />
                  <Line type="monotone" dataKey="economic_score"   name="Economic"   stroke="#00e5a8" strokeWidth={2} dot={false} isAnimationActive={false} />
                  <Line type="monotone" dataKey="technical_score"  name="Technical"  stroke="#ffa502" strokeWidth={2} dot={false} isAnimationActive={false} />
                </LineChart>
              </ResponsiveContainer>
            </div>
          </div>

          {/* Confidence Gauge Card */}
          <div className="card">
            <div className="card-header">
              <span className="card-title">
                <ShieldCheck size={18} color="#00e5a8" /> AI Confidence
              </span>
            </div>
            <div className="gauge-row">
              <Gauge value={avgSent} label="Sentiment" />
              <div className="gauge-info">
                <h3>{avgSent > 60 ? 'Bullish Outlook' : avgSent > 40 ? 'Neutral Zone' : 'Bearish Signal'}</h3>
                <p>
                  Aggregated from political, economic &amp; technical sentiment scores
                  for <strong>{ticker}</strong> as of {latestS.date || '—'}.
                </p>
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* ───── Prediction Engine ───── */}
      <section className="predict-bar">
        <div className="predict-bar-left">
          <h2><Activity size={20} /> Inference Engine</h2>
          <p>Full pipeline: Prices + News + AI Sentiment → LSTM Prediction</p>
          {syncStatus && (
            <div style={{ display: 'flex', gap: '1rem', marginTop: '0.4rem', fontSize: '0.72rem', color: '#5a7f82' }}>
              <span style={{ display: 'flex', alignItems: 'center', gap: 4 }}>
                <Clock size={12} />
                Auto-sync: <strong style={{ color: syncStatus.auto_enabled ? '#00e5a8' : '#ff4757', marginLeft: 3 }}>
                  {syncStatus.auto_enabled ? `ON (${syncStatus.next_auto_sync})` : 'OFF'}
                </strong>
              </span>
              {syncStatus.last_sync && (
                <span>Last sync: <strong style={{ color: '#93b4b7' }}>{syncStatus.last_sync}</strong></span>
              )}
              {syncStatus.market_open && (
                <span style={{ color: '#ffa502' }}>⚠ Market still open</span>
              )}
            </div>
          )}
        </div>
        <div style={{ display: 'flex', gap: '0.75rem', alignItems: 'center' }}>
          <button className="refresh-btn" onClick={handleRefresh} disabled={refreshing || !connected}
            title="Run full pipeline: Data + News + Sentiment scoring">
            <DatabaseZap size={18} className={refreshing ? 'spin' : ''} />
            {refreshing ? 'Running Pipeline…' : 'Full Sync'}
          </button>
          <button className="predict-btn" onClick={handlePredict} disabled={loading || refreshing || !connected}>
            {loading ? 'Computing…' : 'Run Prediction'}
          </button>
        </div>
        {prediction && (
          <div className="predict-result">
            <div className="predict-result-date">Target: {prediction.date}</div>
            <div className={`predict-result-signal ${prediction.prediction?.includes('UP') ? 'up' : 'down'}`}>
              {prediction.prediction}
            </div>
            <div className="predict-result-conf">
              Confidence: <strong>{prediction.confidence}</strong>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
