import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import './Main.css';
import SpaceBackground from './SpaceBackground';

function Main() {
  const [input, setInput] = useState('');
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState('');
  const [darkMode, setDarkMode] = useState(false);
  const navigate = useNavigate();

  const capitalize = (str) => str && str.charAt(0).toUpperCase() + str.slice(1).toLowerCase();

  const handleAnalyze = async () => {
    setLoading(true);
    setError('');
    setResult(null);

    try {
      const response = await fetch('http://localhost:5050/analyze', {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json'
        },
        body: JSON.stringify({ text: input }),
      });

      if (!response.ok) {
        let errMsg = 'Server error';
        try {
          const err = await response.json();
          errMsg = err.error || errMsg;
        } catch (jsonErr) {
          errMsg = response.statusText || errMsg;
        }
        throw new Error(errMsg);
      }

      const data = await response.json();
      setResult(data.sentiment);
    } catch (err) {
      setError(
        err.message === 'Failed to fetch'
          ? 'Could not connect to backend. Check if Flask is running and CORS is enabled.'
          : err.message || 'Something went wrong'
      );
    } finally {
      setLoading(false);
    }
  };

  const handleInputChange = (e) => {
    setInput(e.target.value);
    if (!e.target.value.trim()) setResult(null);
  };

  const getButtonClass = () => {
    if (!input.trim() || !result) return 'analyze-btn';
    if (result.toLowerCase() === 'positive') return 'analyze-btn analyze-positive';
    if (result.toLowerCase() === 'negative') return 'analyze-btn analyze-negative';
    return 'analyze-btn';
  };

  const getButtonLabel = () => {
    if (loading) return 'Analyzing...';
    if (!input.trim()) return 'Analyze';
    if (result && result.toLowerCase() === 'positive') return 'Positive';
    if (result && result.toLowerCase() === 'negative') return 'Negative';
    return 'Analyze';
  };

  return (
    <main className={`main${darkMode ? ' dark' : ''}`}>
      {darkMode && <SpaceBackground />}
      <h1 className="sentiment-logo">SentimentScope</h1>
      <div className="center-container">
        <div className="search-container">
          <input
            type="text"
            className="search-input"
            placeholder="Type your tweet or text here..."
            value={input}
            onChange={handleInputChange}
            onKeyDown={e => {
              if (e.key === 'Enter') handleAnalyze();
            }}
          />
        </div>
        <div className="analyze-button-wrapper">
          <button
            className={getButtonClass()}
            onClick={handleAnalyze}
            disabled={loading || !input.trim()}
          >
            {getButtonLabel()}
          </button>
        </div>
        {/* Removed sentiment result text that appears below button */}
        {error && (
          <div className="sentiment-error">{error}</div>
        )}
      </div>
      <div className="fab-container">
        <button
          className="info-fab"
          onClick={() => navigate('/info')}
          aria-label="Project Info"
          title="Project Info"
        >
          i
        </button>
        <button
          className="darkmode-fab"
          onClick={() => setDarkMode((prev) => !prev)}
          aria-label="Toggle Dark Mode"
          title="Toggle Dark Mode"
        >
          {darkMode ? '🌞' : '🌙'}
        </button>
      </div>
    </main>
  );
}

export default Main;
