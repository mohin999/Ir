import React, { useState, useRef, useEffect, useCallback } from 'react';
import axios from 'axios';
import ReactMarkdown from 'react-markdown';
import './App.css';

const API = axios.create({ baseURL: 'http://localhost:8000', timeout: 60000 });

const DOMAINS = [
  { id: null,         label: 'All Topics',   icon: '◈', color: '#6366f1' },
  { id: 'admissions', label: 'Admissions',   icon: '◉', color: '#0ea5e9' },
  { id: 'calendar',   label: 'Calendar',     icon: '◆', color: '#10b981' },
  { id: 'faculty',    label: 'Faculty',      icon: '◇', color: '#f59e0b' },
];

const SUGGESTED = {
  null:        ["What is the application fee?", "How do I apply for graduate admission?", "What is the tuition?"],
  admissions:  ["What TOEFL score do I need?", "Is the GRE required?", "What is the application deadline?", "How do I apply as an international student?"],
  calendar:    ["When does fall semester start?", "What are the registration dates?", "When are final exams?", "When is spring semester orientation?"],
  faculty:     ["Who teaches computer science?", "How do I contact my academic advisor?", "What research is done in engineering?", "What are the office hours?"],
};

function useScrollBottom(dep) {
  const ref = useRef(null);
  useEffect(() => {
    if (ref.current) ref.current.scrollTop = ref.current.scrollHeight;
  }, [dep]);
  return ref;
}

function DomainBadge({ domain }) {
  const d = DOMAINS.find(x => x.id === domain);
  if (!d || !domain) return null;
  return (
    <span className="domain-badge" style={{ background: d.color + '22', color: d.color, borderColor: d.color + '44' }}>
      {d.icon} {d.label}
    </span>
  );
}

function SourceChip({ source }) {
  const name = source.replace(/\.[^.]+$/, '').replace(/_/g, ' ');
  return <span className="source-chip">{name}</span>;
}

function Message({ msg }) {
  const isUser = msg.role === 'user';
  return (
    <div className={`msg-row ${isUser ? 'user' : 'bot'}`}>
      {!isUser && <div className="avatar bot-av">L</div>}
      <div className={`bubble ${isUser ? 'user-bubble' : 'bot-bubble'}`}>
        {!isUser && msg.domain && <DomainBadge domain={msg.domain} />}
        {isUser
          ? <p>{msg.content}</p>
          : <ReactMarkdown>{msg.content}</ReactMarkdown>
        }
        {!isUser && msg.sources?.length > 0 && (
          <div className="sources-row">
            <span className="src-label">Sources</span>
            {msg.sources.map(s => <SourceChip key={s} source={s} />)}
          </div>
        )}
        {!isUser && msg.confidence > 0 && (
          <div className="confidence-bar-wrap">
            <div className="confidence-bar" style={{ width: `${Math.round(msg.confidence * 100)}%` }} />
            <span className="confidence-text">{Math.round(msg.confidence * 100)}% confidence</span>
          </div>
        )}
        {msg.time && <div className="msg-time">{msg.time}ms</div>}
      </div>
      {isUser && <div className="avatar user-av">S</div>}
    </div>
  );
}

function TypingDots() {
  return (
    <div className="msg-row bot">
      <div className="avatar bot-av">L</div>
      <div className="bubble bot-bubble typing">
        <span /><span /><span />
      </div>
    </div>
  );
}

export default function App() {
  const [activeDomain, setActiveDomain] = useState(null);
  const [messages, setMessages]         = useState([{
    role: 'assistant', content:
      "Hi! I'm the **LTU Assistant**. I can help you with:\n\n- **Admissions** — applications, requirements, fees\n- **Academic Calendar** — semester dates, registration, exams\n- **Faculty** — professors, research, contact info\n\nSelect a topic above or just ask me anything!",
    domain: null, sources: [], confidence: 0,
  }]);
  const [input, setInput]   = useState('');
  const [loading, setLoading] = useState(false);
  const scrollRef = useScrollBottom(messages);
  const inputRef  = useRef(null);

  const send = useCallback(async (text) => {
    const q = (text || input).trim();
    if (!q || loading) return;
    setInput('');
    setMessages(m => [...m, { role: 'user', content: q }]);
    setLoading(true);

    try {
      const { data } = await API.post('/ask', {
        question: q,
        domain: activeDomain,
        include_debug: false,
      });
      setMessages(m => [...m, {
        role: 'assistant',
        content: data.answer,
        domain: data.domain,
        sources: data.sources,
        confidence: data.confidence,
        is_fallback: data.is_fallback,
        time: data.response_time_ms,
      }]);
    } catch (err) {
      setMessages(m => [...m, {
        role: 'assistant',
        content: 'Sorry, I could not connect to the server. Make sure the backend is running.',
        domain: null, sources: [], confidence: 0,
      }]);
    } finally {
      setLoading(false);
      setTimeout(() => inputRef.current?.focus(), 100);
    }
  }, [input, loading, activeDomain]);

  const handleKey = e => {
    if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); }
  };

  const switchDomain = (id) => {
    setActiveDomain(id);
    const d = DOMAINS.find(x => x.id === id);
    setMessages([{
      role: 'assistant',
      content: id
        ? `Switched to **${d.label}** mode. Ask me anything about LTU ${d.label.toLowerCase()}!`
        : "Back to **All Topics** mode. Ask me anything about LTU!",
      domain: id, sources: [], confidence: 0,
    }]);
  };

  const suggestions = SUGGESTED[activeDomain] || SUGGESTED[null];
  const showSuggestions = messages.length === 1;
  const activeColor = DOMAINS.find(x => x.id === activeDomain)?.color || '#6366f1';

  return (
    <div className="app" style={{ '--accent': activeColor }}>
      {/* Header */}
      <header className="header">
        <div className="header-top">
          <div className="brand">
            <div className="logo">LTU</div>
            <div>
              <div className="brand-title">LTU Assistant</div>
              <div className="brand-sub">Hybrid AI · Admissions · Calendar · Faculty</div>
            </div>
          </div>
          <div className="header-status">
            <span className="status-dot" />
            <span>Online</span>
          </div>
        </div>

        {/* Domain tabs */}
        <div className="domain-tabs">
          {DOMAINS.map(d => (
            <button
              key={d.id}
              className={`tab ${activeDomain === d.id ? 'tab-active' : ''}`}
              style={activeDomain === d.id ? { '--tab-color': d.color } : {}}
              onClick={() => switchDomain(d.id)}
            >
              <span className="tab-icon">{d.icon}</span>
              {d.label}
            </button>
          ))}
        </div>
      </header>

      {/* Messages */}
      <main className="messages" ref={scrollRef}>
        <div className="messages-inner">
          {messages.map((m, i) => <Message key={i} msg={m} />)}
          {loading && <TypingDots />}

          {showSuggestions && (
            <div className="suggestions">
              <p className="sug-label">Try asking:</p>
              <div className="sug-grid">
                {suggestions.map(q => (
                  <button key={q} className="sug-btn" onClick={() => send(q)} disabled={loading}>
                    {q}
                  </button>
                ))}
              </div>
            </div>
          )}
        </div>
      </main>

      {/* Input */}
      <footer className="input-area">
        <div className="input-row">
          <textarea
            ref={inputRef}
            className="input-box"
            placeholder={`Ask about LTU ${activeDomain || 'admissions, calendar, faculty'}…`}
            value={input}
            onChange={e => setInput(e.target.value)}
            onKeyDown={handleKey}
            rows={1}
            disabled={loading}
            maxLength={500}
          />
          <button className="send-btn" onClick={() => send()} disabled={!input.trim() || loading}>
            {loading ? '…' : '↑'}
          </button>
        </div>
        <p className="input-hint">Enter to send · Shift+Enter for new line</p>
      </footer>
    </div>
  );
}
