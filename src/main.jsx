import React from 'react';
import { createRoot } from 'react-dom/client';
import MarkdownIt from 'markdown-it';
import katex from 'katex';
import { BookOpen, Play } from 'lucide-react';
import { Editor } from '@monaco-editor/react';
import './styles.css';

const markdown = new MarkdownIt({ html: false, linkify: true });

function App() {
  const route = window.location.pathname;

  return (
    <main className="app-shell" data-react-app="llmforge">
      <header className="app-shell__header">
        <BookOpen aria-hidden="true" size={20} />
        <div>
          <h1>LLMForge</h1>
          <p>React/Vite frontend scaffold</p>
        </div>
      </header>
      <section className="app-shell__panel">
        <p data-route-preview>{route}</p>
        <div
          data-markdown-preview
          dangerouslySetInnerHTML={{ __html: markdown.render('React build is ready for migration.') }}
        />
        <button type="button" className="app-shell__run">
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
