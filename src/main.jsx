import React, { useEffect, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { BookOpen, Moon, Sun } from 'lucide-react';
import { createDefaultLocalState, loadInitialData, saveLocalState } from './api.js';
import { navItems, renderPage, routePath } from './pages.jsx';
import './styles.css';

function App() {
  const [path, setPath] = useState(routePath());
  const [data, setData] = useState(null);
  const [localState, setLocalState] = useState(createDefaultLocalState);
  const [error, setError] = useState(null);
  const [saving, setSaving] = useState(false);

  useEffect(() => {
    let active = true;
    loadInitialData()
      .then((nextData) => {
        if (!active) return;
        setData(nextData);
        setLocalState(nextData.state);
      })
      .catch((reason) => {
        if (active) setError(reason instanceof Error ? reason.message : String(reason));
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const onPopState = () => setPath(routePath());
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  function navigate(event, href) {
    event.preventDefault();
    window.history.pushState({}, '', href);
    setPath(routePath(href));
  }

  async function persistLocalPatch(patch) {
    const nextState = { ...localState, ...patch };
    setLocalState(nextState);
    setSaving(true);
    setError(null);
    try {
      setLocalState(await saveLocalState(nextState));
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setSaving(false);
    }
  }

  function toggleTheme() {
    void persistLocalPatch({ theme: localState.theme === 'dark' ? 'light' : 'dark' });
  }

  return (
    <>
      <header className="site-header">
        <a className="brand" href="/problems" onClick={(event) => navigate(event, '/problems')}>
          <span className="brand-mark">LF</span>
          <span>LLMForge</span>
        </a>
        <nav className="nav-links" aria-label="主导航">
          {navItems.map((item) => <a key={item.href} href={item.href} className={path.startsWith(item.href) ? 'active' : ''} onClick={(event) => navigate(event, item.href)}>{item.label}</a>)}
        </nav>
        <div className="header-actions">
          <button className="icon-button" type="button" data-theme-toggle onClick={toggleTheme} aria-label="切换主题">
            {localState.theme === 'dark' ? <Sun size={16} /> : <Moon size={16} />}
          </button>
          {localState.session ? <span className="session-pill">{localState.session.name || localState.session.email}</span> : <a className="ghost-link" href="/login" onClick={(event) => navigate(event, '/login')}>登录</a>}
        </div>
      </header>
      <main className="page-shell" data-react-app="llmforge" data-route={path}>
        {error ? <section className="notice" role="alert"><h1>数据加载失败</h1><pre>{error}</pre></section> : null}
        {!data && !error ? <LoadingView path={path} /> : null}
        {data ? renderPage({ path, data, localState, onLocalStateChange: persistLocalPatch }) : null}
        {saving ? <p className="app-shell__saving">Saving /api/state...</p> : null}
      </main>
    </>
  );
}

function LoadingView({ path }) {
  return <section className="page-hero" aria-busy="true"><BookOpen aria-hidden="true" size={20} /><p className="eyebrow">Loading</p><h1>{path}</h1><p>正在读取 Python API 数据...</p></section>;
}

createRoot(document.getElementById('app')).render(<App />);
