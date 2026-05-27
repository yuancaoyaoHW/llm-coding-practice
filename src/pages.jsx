import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Bookmark, CheckCircle2, Code2, Heart, LogIn, Play, RotateCcw, Search, Star } from 'lucide-react';
import { Editor } from '@monaco-editor/react';
import MarkdownIt from 'markdown-it';
import renderMathInElement from 'katex/contrib/auto-render';
import { requestJson } from './api.js';

export const navItems = [
  { href: '/problems', label: '题库' },
  { href: '/interview', label: '面试' },
  { href: '/learning', label: '学习路径' },
  { href: '/papers', label: '论文' },
  { href: '/discuss', label: '讨论' },
];

const markdown = new MarkdownIt({ html: false, linkify: true });

function normalizeProblemDraft(value) {
  if (typeof value !== 'string') return '';
  const trimmed = value.trim();
  if (!trimmed.startsWith('{')) return value;
  const parsed = JSON.parse(trimmed);
  if (typeof parsed.python === 'string') return parsed.python;
  return value;
}

const pageMeta = {
  '/problems': ['Problems', '手撕代码', '掌握大模型核心算法，从基础到进阶'],
  '/interview': ['Interview', '大模型面试题库', '覆盖架构、训练、RAG、Agent、对齐等方向的系统化问答。'],
  '/learning': ['Learning', '学习路径', '以阶段目标组织路线、步骤和长文内容，便于按进度推进。'],
  '/papers': ['Papers', '论文速览', '追踪大模型、多模态、Agent 等方向的新论文和中文摘要。'],
  '/discuss': ['Discuss', '社区讨论', '本地展示讨论帖、图片、计数和后续模拟互动入口。'],
  '/login': ['Local account', '登录', '创建本地模拟会话，不连接真实 LLMForge 账号服务。'],
  '/register': ['Local account', '注册', '生成本地模拟用户，用于后续收藏、点赞和学习进度。'],
};

function pageKey(path) {
  if (path.startsWith('/problems/')) return '/problems';
  return pageMeta[path] ? path : '/problems';
}

export function routePath(pathname = window.location.pathname) {
  return pathname === '/' ? '/problems' : pathname;
}

export function renderPage(props) {
  const path = routePath(props.path);
  if (path.startsWith('/problems/')) return <ProblemDetailPage {...props} slug={path.split('/').filter(Boolean)[1]} />;
  if (path === '/interview') return <InterviewPage {...props} />;
  if (path === '/learning') return <LearningPage {...props} />;
  if (path === '/papers') return <PapersPage {...props} />;
  if (path === '/discuss') return <DiscussPage {...props} />;
  if (path === '/login' || path === '/register') return <AuthPage {...props} mode={path === '/register' ? 'register' : 'login'} />;
  return <ProblemsPage {...props} />;
}

export function PageHero({ path }) {
  const [eyebrow, title, description] = pageMeta[pageKey(path)];
  return <section className="page-hero"><p className="eyebrow">{eyebrow}</p><h1>{title}</h1><p>{description}</p></section>;
}

export function ProblemsPage({ data, localState, onLocalStateChange, path }) {
  const [filters, setFilters] = useState({ search: '', difficulty: '全部难度', category: '全部分类' });
  const problems = data.problems.problems;
  const categories = ['全部分类', ...Array.from(new Set(problems.map((item) => item.category))).sort()];
  const visible = problems.filter((item) => {
    const text = `${item.title} ${item.slug} ${item.category} ${item.difficulty}`.toLowerCase();
    return text.includes(filters.search.trim().toLowerCase())
      && (filters.difficulty === '全部难度' || item.difficulty === filters.difficulty)
      && (filters.category === '全部分类' || item.category === filters.category);
  });
  const mastered = localState.mastered || [];
  const favorites = localState.favorites || [];

  return <><PageHero path={path} />
    <section className="progress-card"><strong>{mastered.length} / {problems.length} 题</strong><span>{favorites.length} 收藏</span></section>
    <section className="problem-toolbar" data-problem-filters>
      <Search aria-hidden="true" size={16} />
      <input aria-label="搜索题目" value={filters.search} onChange={(event) => setFilters({ ...filters, search: event.target.value })} />
      <select aria-label="难度" value={filters.difficulty} onChange={(event) => setFilters({ ...filters, difficulty: event.target.value })}>
        {['全部难度', 'EASY', 'MEDIUM', 'HARD'].map((item) => <option key={item}>{item}</option>)}
      </select>
      <select aria-label="分类" value={filters.category} onChange={(event) => setFilters({ ...filters, category: event.target.value })}>
        {categories.map((item) => <option key={item}>{item}</option>)}
      </select>
    </section>
    <section className="problem-grid">
      {visible.map((problem) => <article className="item-card problem-card" key={problem.slug}>
        <a href={`/problems/${problem.slug}`}>{problem.title}</a>
        <p>{problem.category} · {problem.difficulty}</p>
        <button type="button" data-toggle-favorite={problem.slug} onClick={() => onLocalStateChange({ favorites: toggleId(favorites, problem.slug) })}><Star size={16} />收藏</button>
        <button type="button" data-toggle-mastered={problem.slug} onClick={() => onLocalStateChange({ mastered: toggleId(mastered, problem.slug) })}><CheckCircle2 size={16} />掌握</button>
      </article>)}
    </section>
  </>;
}

export function InterviewPage({ data, localState, onLocalStateChange, path }) {
  const categories = data.interview.categories;
  const [activeSlug, setActiveSlug] = useState(categories[0]?.slug);
  const [expanded, setExpanded] = useState(null);
  const active = categories.find((item) => item.slug === activeSlug) || categories[0];
  return <><PageHero path={path} /><section className="split-layout">
    <aside className="rail">{categories.map((category) => <button type="button" key={category.slug} data-interview-category={category.slug} onClick={() => setActiveSlug(category.slug)}>{category.name}</button>)}</aside>
    <div className="list-panel">{(active?.questions || []).map((question) => <article className="list-row" key={question.id}>
      <button type="button" data-toggle-answer={question.id} onClick={() => setExpanded(expanded === question.id ? null : question.id)}>{question.question}</button>
      {expanded === question.id ? <MarkdownBlock value={question.answer} /> : null}
      <button type="button" onClick={() => onLocalStateChange({ favorites: toggleId(localState.favorites, question.id) })}>收藏</button>
      <button type="button" onClick={() => onLocalStateChange({ mastered: toggleId(localState.mastered, question.id) })}>掌握</button>
    </article>)}</div>
  </section></>;
}

export function LearningPage({ data, localState, onLocalStateChange, path }) {
  const paths = data.learningPaths.learningPaths;
  const [activeId, setActiveId] = useState(paths[0]?.id);
  const [expanded, setExpanded] = useState(null);
  const active = paths.find((item) => item.id === activeId) || paths[0];
  const progress = localState.learningProgress || {};
  const done = progress[active?.id] || [];
  return <><PageHero path={path} /><section className="split-layout">
    <aside className="rail">{paths.map((item) => <button type="button" key={item.id} onClick={() => setActiveId(item.id)}>{item.title}</button>)}</aside>
    <div className="list-panel">{(active?.steps || []).map((step) => <article className="list-row" key={step.id}>
      <button type="button" data-toggle-step={step.id} onClick={() => setExpanded(expanded === step.id ? null : step.id)}>{step.title}</button>
      <label><input data-toggle-progress={step.id} type="checkbox" checked={done.includes(step.id)} onChange={(event) => {
        const next = event.target.checked ? Array.from(new Set([...done, step.id])) : done.filter((id) => id !== step.id);
        onLocalStateChange({ learningProgress: { ...progress, [active.id]: next } });
      }} />完成</label>
      {expanded === step.id ? <MarkdownBlock value={step.content} /> : null}
    </article>)}</div>
  </section></>;
}

export function PapersPage({ data, path }) {
  const [category, setCategory] = useState('全部分类');
  const categories = ['全部分类', ...Array.from(new Set(data.papers.papers.map((paper) => paper.primaryCategory))).sort()];
  const papers = data.papers.papers.filter((paper) => category === '全部分类' || paper.primaryCategory === category);
  return <><PageHero path={path} /><section className="toolbar-band"><select data-paper-category value={category} onChange={(event) => setCategory(event.target.value)}>{categories.map((item) => <option key={item}>{item}</option>)}</select></section>
    <section className="list-panel">{papers.map((paper) => <article className="list-row" key={paper.id || paper.title}><h2>{paper.titleZh || paper.title}</h2><p>{paper.tldr || paper.abstractPreview}</p><span>{paper.primaryCategory}</span></article>)}</section></>;
}

export function DiscussPage({ data, localState, onLocalStateChange, path }) {
  const posts = [...(localState.posts || []), ...data.posts.posts];
  const likes = localState.likes || [];
  const bookmarks = localState.bookmarks || [];
  function submitPost(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const post = { id: `local-${Date.now()}`, title: form.title.value, content: form.content.value, authorName: 'Local User', createdAt: new Date().toISOString() };
    onLocalStateChange({ posts: [post, ...(localState.posts || [])] });
    form.reset();
  }
  return <><PageHero path={path} /><section className="new-post-panel"><form data-new-post-form onSubmit={submitPost}><input name="title" placeholder="标题" required /><textarea name="content" placeholder="内容" required /><button type="submit">发布到本地</button></form></section>
    <section className="card-grid discuss-grid">{posts.map((post) => <article className="item-card" key={post.id}><h2>{post.title}</h2><p>{post.content}</p><button type="button" data-toggle-like={post.id} onClick={() => onLocalStateChange({ likes: toggleId(likes, post.id) })}><Heart size={16} />赞</button><button type="button" data-toggle-bookmark={post.id} onClick={() => onLocalStateChange({ bookmarks: toggleId(bookmarks, post.id) })}><Bookmark size={16} />书签</button></article>)}</section></>;
}

export function AuthPage({ localState, onLocalStateChange, mode, path }) {
  function submitAuth(event) {
    event.preventDefault();
    const form = event.currentTarget;
    const email = form.email.value.trim();
    onLocalStateChange({ session: { email, name: form.name?.value || email.split('@')[0], simulated: true, mode } });
  }
  return <><PageHero path={path} /><section className="auth-layout"><form data-auth-form={mode} onSubmit={submitAuth}>{mode === 'register' ? <label>昵称<input name="name" defaultValue="Local User" /></label> : null}<label>邮箱<input name="email" type="email" defaultValue={localState.session?.email || 'local@example.test'} required /></label><label>密码<input name="password" type="password" defaultValue="local-only" required /></label><button type="submit"><LogIn size={16} />{mode === 'register' ? '注册' : '登录'}</button></form></section></>;
}


export function ProblemDetailPage({ data, localState, onLocalStateChange, path, slug }) {
  const summary = data.problems.problems.find((item) => item.slug === slug);
  const [detail, setDetail] = useState(null);
  const [error, setError] = useState(null);
  const [activeDetailTab, setActiveDetailTab] = useState('description');
  const [activeWorkspaceTab, setActiveWorkspaceTab] = useState('problem');
  const [activeCase, setActiveCase] = useState(0);
  const [code, setCode] = useState(normalizeProblemDraft(localState.problemDrafts?.[slug]));
  const [runResult, setRunResult] = useState(localState.recentRuns?.[slug]?.result || null);
  const [running, setRunning] = useState(false);

  useEffect(() => {
    let active = true;
    setDetail(null);
    setError(null);
    requestJson(`/api/problems/${slug}`)
      .then((payload) => {
        if (!active) return;
        setDetail(payload);
        setCode(normalizeProblemDraft(localState.problemDrafts?.[slug]) || payload.starterCode || '');
      })
      .catch((reason) => {
        if (active) setError(reason instanceof Error ? reason.message : String(reason));
      });
    return () => {
      active = false;
    };
  }, [slug]);

  if (!summary) return <><PageHero path={path} /><section className="notice"><h1>题目不存在</h1><p>{slug}</p></section></>;
  if (error) return <><PageHero path={path} /><section className="notice"><h1>题目加载失败</h1><pre>{error}</pre></section></>;
  if (!detail) return <><PageHero path={path} /><section className="detail-loading">Loading problem detail...</section></>;

  const detailTabs = [
    ['description', '题目描述', detail.description],
    ['explanation', '知识解析', detail.explanation],
    ['solution', '参考答案', detail.solutionCode],
    ['submissions', '提交记录', '本地练习模式会记录最近运行结果。'],
    ['discussion', '讨论', '讨论区会在后续接入社区数据。'],
  ];
  const selectedTab = detailTabs.find(([id]) => id === activeDetailTab) || detailTabs[0];
  const currentCase = detail.testCases[activeCase] || detail.testCases[0];
  const recentRun = localState.recentRuns?.[slug];

  function updateCode(nextCode) {
    setCode(nextCode || '');
    onLocalStateChange({ problemDrafts: { ...(localState.problemDrafts || {}), [slug]: nextCode || '' } });
  }

  function loadSolution() {
    updateCode(detail.solutionCode || detail.starterCode || '');
  }

  function resetStarter() {
    updateCode(detail.starterCode || '');
  }

  async function runTests() {
    setRunning(true);
    setRunResult({ error: '运行中...' });
    try {
      const response = await fetch('/api/run', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ slug, code }),
      });
      const payload = await response.json();
      const nextResult = response.ok ? payload : { error: JSON.stringify(payload, null, 2) };
      setRunResult(nextResult);
      onLocalStateChange({
        recentRuns: {
          ...(localState.recentRuns || {}),
          [slug]: { result: nextResult, updatedAt: new Date().toISOString() },
        },
      });
    } catch (reason) {
      setRunResult({ error: reason instanceof Error ? reason.message : String(reason) });
    } finally {
      setRunning(false);
    }
  }

  return <>
    <section className="problem-detail-hero">
      <a href="/problems">返回题库</a>
      <p className="eyebrow">{detail.category} · {detail.difficulty}</p>
      <h1>{detail.title}</h1>
      <p>{detail.slug} · {detail.testCases.length} public cases</p>
    </section>
    <div className="workspace-tabs" data-mobile-workspace-tab>
      {['problem', 'editor', 'results'].map((tab) => <button type="button" key={tab} className={activeWorkspaceTab === tab ? 'active' : ''} onClick={() => setActiveWorkspaceTab(tab)}>{tab}</button>)}
    </div>
    <section className="problem-workspace" data-active-workspace={activeWorkspaceTab}>
      <article className="detail-copy workspace-pane-problem" data-workspace-pane="problem">
        <div className="detail-tabs" role="tablist">
          {detailTabs.map(([id, label]) => <button type="button" key={id} className={activeDetailTab === id ? 'active' : ''} data-detail-tab={id} onClick={() => setActiveDetailTab(id)}>{label}</button>)}
        </div>
        <h2>{selectedTab[1]}</h2>
        <MarkdownBlock value={selectedTab[2]} />
      </article>
      <section className="editor-pane workspace-pane-editor" data-workspace-pane="editor">
        <div className="runner-toolbar">
          <h2><Code2 size={18} /> Python</h2>
          <div>
            <button type="button" data-load-solution={slug} onClick={loadSolution}>载入参考代码</button>
            <button type="button" onClick={resetStarter}><RotateCcw size={14} />重置</button>
            <button type="button" data-run-tests={slug} onClick={runTests} disabled={running}><Play size={14} />{running ? '运行中...' : '运行测试'}</button>
          </div>
        </div>
        <Editor height="62vh" language="python" value={code} onChange={(value) => updateCode(value || '')} options={{ minimap: { enabled: false }, fontSize: 14 }} />
      </section>
      <aside className="result-pane workspace-pane-results" data-workspace-pane="results">
        <h2>公开测试</h2>
        <div className="case-tabs" role="tablist">
          {detail.testCases.map((test, index) => <button type="button" key={test.name || index} className={index === activeCase ? 'active' : ''} data-public-case-tab={slug} onClick={() => setActiveCase(index)}>{test.name || `Case ${index + 1}`}</button>)}
        </div>
        <section className="test-case">
          <strong>{currentCase?.name || 'Case 1'}</strong>
          <pre>{currentCase?.input || ''}</pre>
          <pre>{currentCase?.expectedOutput || ''}</pre>
        </section>
        {recentRun && !runResult ? <p className="local-state-note">本地最近运行 · {new Date(recentRun.updatedAt).toLocaleString()}</p> : null}
        <h2>运行结果</h2>
        <RunResult payload={runResult} />
      </aside>
    </section>
  </>;
}


function MarkdownBlock({ value }) {
  const ref = useRef(null);
  const html = useMemo(() => markdown.render(String(value || '')), [value]);

  useEffect(() => {
    if (!ref.current) return;
    renderMathInElement(ref.current, {
      delimiters: [
        { left: '$$', right: '$$', display: true },
        { left: '$', right: '$', display: false },
      ],
      throwOnError: false,
    });
  }, [html]);

  return <div ref={ref} className="markdown-block" dangerouslySetInnerHTML={{ __html: html }} />;
}

function RunResult({ payload }) {
  if (!payload) return <p className="run-empty">尚未运行。</p>;
  if (payload.error) return <pre className="run-output" data-run-stderr data-run-traceback>{payload.error}</pre>;
  return <div className="practice-output">
    {payload.stdout ? <section data-run-stdout><strong>stdout</strong><pre>{payload.stdout}</pre></section> : null}
    {(payload.results || []).map((item) => <section className={`run-case-card ${item.ok ? 'pass' : 'fail'}`} key={item.name}>
      <div className="run-case-heading"><strong>{item.name}</strong><span data-run-case-status>{item.ok ? 'PASS' : 'FAIL'}</span></div>
      {item.error ? <pre data-run-traceback>{item.error}</pre> : <div className="run-comparison"><pre>{item.actual}</pre><pre>{item.expected}</pre></div>}
    </section>)}
  </div>;
}

function toggleId(list = [], id) {
  return list.includes(id) ? list.filter((item) => item !== id) : [...list, id];
}
