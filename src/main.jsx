import React, { useEffect, useMemo, useState } from 'react';
import { createRoot } from 'react-dom/client';
import MarkdownIt from 'markdown-it';
import katex from 'katex';
import { BookOpen, Heart, Moon, Play, UserRound } from 'lucide-react';
import { Editor } from '@monaco-editor/react';
import { createDefaultLocalState, loadInitialData, saveLocalState } from './api.js';
import './styles.css';

const markdown = new MarkdownIt({ html: false, linkify: true });

function App() {
  const route = window.location.pathname;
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

  const firstProblem = data?.problems?.problems?.[0];
  const markdownHtml = useMemo(
    () => markdown.render(data ? 'React is connected to the existing Python APIs.' : 'Loading API data...'),
    [data],
  );

  async function persistLocalState(nextState) {
    setSaving(true);
    setError(null);
    try {
      const saved = await saveLocalState(nextState);
      setLocalState(saved);
    } catch (reason) {
      setError(reason instanceof Error ? reason.message : String(reason));
    } finally {
      setSaving(false);
    }
  }

  function toggleTheme() {
    const nextTheme = localState.theme === 'dark' ? 'light' : 'dark';
    void persistLocalState({ ...localState, theme: nextTheme });
  }

  function simulateSession() {
    const session = localState.session ? null : { email: 'local@example.test' };
    void persistLocalState({ ...localState, session });
  }

  function toggleFavorite() {
    if (!firstProblem) return;
    const exists = localState.favorites.includes(firstProblem.slug);
    const favorites = exists
      ? localState.favorites.filter((slug) => slug !== firstProblem.slug)
      : [...localState.favorites, firstProblem.slug];
    void persistLocalState({ ...localState, favorites });
  }

  return (
    <main className="app-shell" data-react-app="llmforge" data-route={route}>
      <header className="app-shell__header">
        <BookOpen aria-hidden="true" size={20} />
        <div>
          <h1>LLMForge</h1>
          <p>{data ? `${data.problems.count} problems loaded` : 'Loading Python API data'}</p>
        </div>
      </header>

      {error ? <p className="app-shell__error" role="alert">{error}</p> : null}

      <section className="app-shell__panel" aria-busy={!data}>
        <p data-route-preview>{route}</p>
        <div data-markdown-preview dangerouslySetInnerHTML={{ __html: markdownHtml }} />
        <dl className="app-shell__stats">
          <div><dt>Interview</dt><dd>{data?.interview?.questionCount ?? '...'}</dd></div>
          <div><dt>Learning</dt><dd>{data?.learningPaths?.count ?? '...'}</dd></div>
          <div><dt>Papers</dt><dd>{data?.papers?.count ?? '...'}</dd></div>
          <div><dt>Posts</dt><dd>{data?.posts?.count ?? '...'}</dd></div>
        </dl>
        <div className="app-shell__actions">
          <button type="button" onClick={toggleTheme} disabled={!data || saving} data-action="theme">
            <Moon aria-hidden="true" size={16} />
            {localState.theme}
          </button>
          <button type="button" onClick={simulateSession} disabled={!data || saving} data-action="session">
            <UserRound aria-hidden="true" size={16} />
            {localState.session ? 'Logout' : 'Login' }
          </button>
          <button type="button" onClick={toggleFavorite} disabled={!firstProblem || saving} data-action="favorite">
            <Heart aria-hidden="true" size={16} />
            {firstProblem?.slug ?? 'No problem'}
          </button>
        </div>
        {saving ? <p className="app-shell__saving">Saving /api/state...</p> : null}
        <button type="button" className="app-shell__run" disabled={!data}>
          <Play aria-hidden="true" size={16} />
          Run controls loading
        </button>
      </section>

      <div className="app-shell__editor" data-monaco-placeholder>
        <Editor height="1px" language="python" value="# Monaco dependency wired" options={{ readOnly: true, minimap: { enabled: false } }} />
      </div>
      <span hidden>{katex.version}</span>
    </main>
  );
}

createRoot(document.getElementById('app')).render(<App />);
