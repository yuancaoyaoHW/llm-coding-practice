const app = document.getElementById("app");

const navItems = [
  { href: "/problems", label: "题库" },
  { href: "/interview", label: "面试" },
  { href: "/learning", label: "学习路径" },
  { href: "/papers", label: "论文" },
  { href: "/discuss", label: "讨论" },
];

const pageMeta = {
  "/problems": {
    eyebrow: "Problems",
    title: "手撕代码",
    description: "掌握大模型核心算法，从基础到进阶",
  },
  "/interview": {
    eyebrow: "Interview",
    title: "大模型面试题库",
    description: "覆盖架构、训练、RAG、Agent、对齐等方向的系统化问答。",
  },
  "/learning": {
    eyebrow: "Learning",
    title: "学习路径",
    description: "以阶段目标组织路线、步骤和长文内容，便于按进度推进。",
  },
  "/papers": {
    eyebrow: "Papers",
    title: "论文速览",
    description: "追踪大模型、多模态、Agent 等方向的新论文和中文摘要。",
  },
  "/discuss": {
    eyebrow: "Discuss",
    title: "社区讨论",
    description: "本地展示讨论帖、图片、计数和后续模拟互动入口。",
  },
  "/login": {
    eyebrow: "Local account",
    title: "登录",
    description: "创建本地模拟会话，不连接真实 LLMForge 账号服务。",
  },
  "/register": {
    eyebrow: "Local account",
    title: "注册",
    description: "生成本地模拟用户，用于后续收藏、点赞和学习进度。",
  },
};

const state = {
  data: null,
  error: null,
  loading: true,
  theme: localStorage.getItem("theme") || "light",
  problemFilters: {
    search: "",
    difficulty: "全部难度",
    category: "全部分类",
  },
  problemDetails: {},
  detailErrors: {},
  loadingDetails: new Set(),
  editorCode: {},
  publicTestCases: {},
  runResults: {},
  running: new Set(),
  localState: null,
  selectedInterviewCategory: null,
  expandedInterview: null,
  selectedLearningPath: null,
  expandedLearningStep: null,
  paperCategory: "全部分类",
};

document.documentElement.dataset.theme = state.theme;

function escapeHtml(value) {
  return String(value ?? "").replace(/[&<>"']/g, (char) => {
    return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[char];
  });
}

function routePath() {
  const path = window.location.pathname;
  if (path === "/") return "/problems";
  return path;
}

function setTheme(theme) {
  state.theme = theme;
  localStorage.setItem("theme", theme);
  document.documentElement.dataset.theme = theme;
  render();
}

async function fetchJson(path) {
  const response = await fetch(path);
  if (!response.ok) throw new Error(`${path} ${response.status}: ${await response.text()}`);
  return response.json();
}

async function loadData() {
  state.loading = true;
  render();
  try {
    const [problems, interview, learning, papers, posts, postConfig, localState] = await Promise.all([
      fetchJson("/api/problems"),
      fetchJson("/api/interview"),
      fetchJson("/api/learning-paths"),
      fetchJson("/api/papers"),
      fetchJson("/api/posts"),
      fetchJson("/api/posts/config"),
      fetchJson("/api/state"),
    ]);
    state.data = { problems, interview, learning, papers, posts, postConfig };
    state.localState = localState;
    state.selectedInterviewCategory =
      state.selectedInterviewCategory || interview.categories[0]?.slug || null;
    state.selectedLearningPath = state.selectedLearningPath || learning.learningPaths[0]?.id || null;
    state.error = null;
  } catch (error) {
    state.error = error;
  } finally {
    state.loading = false;
    render();
  }
}

function mergeLocalStatePatch(patch) {
  state.localState = { ...(state.localState || {}), ...patch };
}

async function saveLocalState(patch, shouldRender = true) {
  const response = await fetch("/api/state", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(patch),
  });
  if (!response.ok) throw new Error(await response.text());
  state.localState = await response.json();
  if (shouldRender) render();
}

function saveProblemDraft(slug, code) {
  const problemDrafts = { ...(state.localState?.problemDrafts || {}), [slug]: code };
  mergeLocalStatePatch({ problemDrafts });
  return saveLocalState({ problemDrafts }, false);
}

function saveRecentRun(slug, result) {
  const recentRuns = {
    ...(state.localState?.recentRuns || {}),
    [slug]: { result, updatedAt: new Date().toISOString() },
  };
  mergeLocalStatePatch({ recentRuns });
  return saveLocalState({ recentRuns }, false);
}

function toggleId(list, id) {
  return list.includes(id) ? list.filter((item) => item !== id) : [...list, id];
}

async function loadProblemDetail(slug) {
  if (state.problemDetails[slug] || state.loadingDetails.has(slug)) return;
  state.loadingDetails.add(slug);
  render();
  try {
    const detail = await fetchJson(`/api/problems/${slug}`);
    state.problemDetails[slug] = detail;
    state.editorCode[slug] = state.editorCode[slug] ?? state.localState?.problemDrafts?.[slug] ?? starterCode(detail);
    delete state.detailErrors[slug];
  } catch (error) {
    state.detailErrors[slug] = error;
  } finally {
    state.loadingDetails.delete(slug);
    render();
  }
}

function navigate(href) {
  if (window.location.pathname !== href) {
    history.pushState({}, "", href);
  }
  render();
}

function shell(content) {
  const path = routePath();
  const auth = path === "/login" || path === "/register";
  const session = state.localState?.session;
  return `
    <header class="site-header">
      <a class="brand" href="/problems" data-link>
        <span class="brand-mark">LF</span>
        <span>LLMForge</span>
      </a>
      <nav class="nav-links" aria-label="主导航">
        ${navItems
          .map(
            (item) => `
              <a href="${item.href}" data-link class="${path.startsWith(item.href) ? "active" : ""}">
                ${item.label}
              </a>
            `,
          )
          .join("")}
      </nav>
      <div class="header-actions">
        <button class="icon-button" type="button" data-theme-toggle title="切换主题" aria-label="切换主题">
          ${state.theme === "dark" ? "☀" : "◐"}
        </button>
        ${
          session
            ? `<span class="session-pill">${escapeHtml(session.name || session.email)}</span><button class="ghost-link" type="button" data-logout>退出</button>`
            : `<a class="ghost-link ${auth ? "active" : ""}" href="/login" data-link>登录</a>`
        }
      </div>
    </header>
    <main class="page-shell">${content}</main>
  `;
}

function pageHero(path) {
  const meta = pageMeta[path] || pageMeta["/problems"];
  return `
    <section class="page-hero">
      <div>
        <p class="eyebrow">${meta.eyebrow}</p>
        <h1>${meta.title}</h1>
        <p>${meta.description}</p>
      </div>
    </section>
  `;
}

function statStrip() {
  const data = state.data;
  if (!data) return "";
  return `
    <section class="stats-strip" aria-label="站点数据">
      ${statItem(data.problems.count, "道题目")}
      ${statItem(data.interview.questionCount, "面试问答")}
      ${statItem(data.learning.count, "条路线")}
      ${statItem(data.papers.count, "篇论文")}
    </section>
  `;
}

function statItem(value, label) {
  return `<div><strong>${escapeHtml(value)}</strong><span>${label}</span></div>`;
}

function problemDifficultyLabel(value) {
  return { EASY: "简单", MEDIUM: "中等", HARD: "困难" }[value] || value;
}

function problemCardMeta(item) {
  const acceptance =
    item.acceptanceRate === null || item.acceptanceRate === undefined
      ? "暂无"
      : `${Number(item.acceptanceRate).toFixed(1)}%`;
  const attempts =
    item.totalSubmissions === null || item.totalSubmissions === undefined
      ? "暂无提交"
      : `${item.totalSubmissions} 次提交`;
  const timeLimit = item.difficulty === "HARD" ? "10000ms" : "5000ms";
  return { acceptance, attempts, timeLimit, memory: "512MB" };
}

function difficultyCounts(problems) {
  return problems.reduce(
    (counts, item) => ({ ...counts, [item.difficulty]: (counts[item.difficulty] || 0) + 1 }),
    { EASY: 0, MEDIUM: 0, HARD: 0 },
  );
}

function renderActivityHeatmap() {
  const months = ["Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec", "Jan", "Feb", "Mar", "Apr", "May"];
  return `
    <div class="activity-heatmap" aria-hidden="true">
      <div class="heatmap-months">${months.map((month) => `<span>${month}</span>`).join("")}</div>
      <div class="heatmap-grid">
        ${Array.from({ length: 96 }, (_, index) => `<span class="${index === 95 ? "active" : ""}"></span>`).join("")}
      </div>
    </div>
  `;
}

function renderDifficultyDistribution(problems) {
  const counts = difficultyCounts(problems);
  const total = Math.max(problems.length, 1);
  const segments = [
    ["EASY", "简单"],
    ["MEDIUM", "中等"],
    ["HARD", "困难"],
  ];
  return `
    <section class="difficulty-distribution" aria-label="难度分布">
      <div class="distribution-heading">
        <span>难度分布</span>
        <span>共 ${problems.length} 题</span>
      </div>
      <div class="distribution-bar">
        ${segments
          .map(([key]) => `<span class="difficulty-${key.toLowerCase()}" style="width: ${(counts[key] / total) * 100}%"></span>`)
          .join("")}
      </div>
      <div class="distribution-legend">
        ${segments
          .map(
            ([key, label]) => `
              <span><i class="difficulty-${key.toLowerCase()}"></i>${label} ${counts[key]} <em>(${Math.round((counts[key] / total) * 100)}%)</em></span>
            `,
          )
          .join("")}
      </div>
    </section>
  `;
}

function starterCode(problem) {
  if (!problem) return "";
  if (typeof problem.starterCode !== "string") return "";
  try {
    const parsed = JSON.parse(problem.starterCode);
    return parsed.python || Object.values(parsed)[0] || "";
  } catch (error) {
    return problem.starterCode;
  }
}

const markdownRenderer = window.markdownit({
  html: false,
  linkify: true,
  typographer: true,
});

function compactMarkdown(value) {
  return markdownRenderer.render(String(value || "").replace(/\n{3,}/g, "\n\n"));
}

function renderMath(root) {
  renderMathInElement(root, {
    delimiters: [
      { left: "$$", right: "$$", display: true },
      { left: "$", right: "$", display: false },
    ],
    ignoredTags: ["script", "noscript", "style", "textarea", "pre", "code"],
  });
}

function plainText(value) {
  return String(value || "")
    .replace(/&gt;/g, ">")
    .replace(/!\[[^\]]*]\([^)]+\)/g, "")
    .replace(/[#*_`>|$]/g, "")
    .replace(/\n{3,}/g, "\n\n")
    .trim();
}

function postImages(post) {
  const fromField = Array.isArray(post.images) ? post.images : [];
  const fromMarkdown = Array.from(String(post.content || "").matchAll(/!\[[^\]]*]\(([^)]+)\)/g)).map(
    (match) => match[1],
  );
  return [...fromField, ...fromMarkdown].filter(Boolean).slice(0, 3);
}

function filteredProblems() {
  const filters = state.problemFilters;
  return state.data.problems.problems.filter((item) => {
    const text = `${item.title} ${item.slug} ${item.category} ${item.difficulty}`.toLowerCase();
    const matchesSearch = text.includes(filters.search.trim().toLowerCase());
    const matchesDifficulty =
      filters.difficulty === "全部难度" || item.difficulty === filters.difficulty;
    const matchesCategory = filters.category === "全部分类" || item.category === filters.category;
    return matchesSearch && matchesDifficulty && matchesCategory;
  });
}

function renderProblems() {
  const items = filteredProblems();
  const filters = state.problemFilters;
  const allProblems = state.data.problems.problems;
  const difficulties = ["全部难度", "EASY", "MEDIUM", "HARD"];
  const categories = [
    "全部分类",
    ...Array.from(new Set(allProblems.map((item) => item.category))).sort(),
  ];
  const mastered = state.localState?.mastered || [];
  const favorites = state.localState?.favorites || [];
  const randomProblem = allProblems[Math.floor(Math.random() * allProblems.length)] || allProblems[0];
  return `
    <section class="problem-overview">
      <div class="overview-copy">
        <p class="eyebrow"><span></span> Problems</p>
        <h1>手撕代码</h1>
        <p>掌握大模型核心算法，从基础到进阶</p>
      </div>
      ${renderActivityHeatmap()}
      <div class="overview-actions">
        <a class="primary-action" href="/problems/${escapeHtml(randomProblem?.slug || "weight-init")}" data-link>随机一题 <strong>${allProblems.length}</strong></a>
        <button type="button" data-reset-problems>收藏</button>
      </div>
    </section>
    <section class="progress-card" aria-label="题库进度">
      <div class="progress-copy">
        <strong>通过进度</strong>
        <div class="progress-track"><span style="width: ${(mastered.length / Math.max(allProblems.length, 1)) * 100}%"></span></div>
        <p>${Math.round((mastered.length / Math.max(allProblems.length, 1)) * 100)}% 已通过</p>
      </div>
      <div class="progress-numbers">
        <strong>${mastered.length} / ${allProblems.length} 题</strong>
        <span><b>${allProblems.length}</b>总题数</span>
        <span><b>${mastered.length}</b>已通过</span>
        <span><b>${favorites.length}</b>收藏</span>
      </div>
    </section>
    ${renderDifficultyDistribution(allProblems)}
    <section class="problem-toolbar" data-problem-filters>
      <input type="search" data-filter="search" value="${escapeHtml(filters.search)}" placeholder="搜索题目..." aria-label="搜索题目" />
      <select data-filter="difficulty" aria-label="难度">
        ${difficulties
          .map(
            (difficulty) =>
              `<option value="${difficulty}" ${filters.difficulty === difficulty ? "selected" : ""}>${escapeHtml(problemDifficultyLabel(difficulty))}</option>`,
          )
          .join("")}
      </select>
      <select data-filter="category" aria-label="分类">
        ${categories
          .map(
            (category) =>
              `<option value="${escapeHtml(category)}" ${filters.category === category ? "selected" : ""}>${escapeHtml(category)}</option>`,
          )
          .join("")}
      </select>
      <button class="icon-button" type="button" data-reset-problems title="重置" aria-label="重置筛选">↻</button>
    </section>
    <p class="result-summary">⌁ 全部题目 · 显示 ${items.length} / ${allProblems.length} 道题</p>
    <section class="problem-grid">
      ${
        items.length
          ? items
              .map((item) => {
                const meta = problemCardMeta(item);
                return `
                  <a class="item-card problem-card" href="/problems/${item.slug}" data-link>
                    <h2>${escapeHtml(item.title)}</h2>
                    <div class="card-topline">
                      <span class="badge difficulty-${item.difficulty.toLowerCase()}">${escapeHtml(problemDifficultyLabel(item.difficulty))}</span>
                      <span class="badge category-badge">${escapeHtml(item.category)}</span>
                    </div>
                    <div class="problem-card-meta">
                      <span>◎ ${escapeHtml(meta.acceptance)}</span>
                      <span>♙ ${escapeHtml(meta.attempts)}</span>
                      <span>◷ ${escapeHtml(meta.timeLimit)}</span>
                      <span>&lt;/&gt; ${escapeHtml(meta.memory)}</span>
                    </div>
                  </a>
                `;
              })
              .join("")
          : `<article class="empty-state"><h2>没有匹配的题目</h2><p>换一个关键词，或重置筛选条件。</p></article>`
      }
    </section>
  `;
}


function renderProblemDetail(path) {
  const slug = path.split("/").filter(Boolean)[1];
  const summary = state.data.problems.problems.find((item) => item.slug === slug);
  const detail = state.problemDetails[slug];
  const error = state.detailErrors[slug];
  if (!summary) {
    return `
      ${pageHero("/problems")}
      <section class="notice"><h1>题目不存在</h1><p>${escapeHtml(slug)}</p></section>
    `;
  }
  if (error) {
    return `
      ${pageHero("/problems")}
      <section class="notice"><h1>题目加载失败</h1><pre>${escapeHtml(error.stack || error.message)}</pre></section>
    `;
  }
  if (!detail) {
    loadProblemDetail(slug);
    return `
      ${pageHero("/problems")}
      <section class="detail-loading"><article class="item-card skeleton"></article><article class="item-card skeleton"></article></section>
    `;
  }
  const code = state.editorCode[slug] ?? starterCode(detail);
  const recentRun = state.localState?.recentRuns?.[slug];
  const result = state.runResults[slug] ?? recentRun?.result;
  const recentRunLabel = recentRun && !state.runResults[slug] ? `<p class="local-state-note">本地最近运行 · ${escapeHtml(new Date(recentRun.updatedAt).toLocaleString())}</p>` : "";
  const activeCaseIndex = state.publicTestCases[slug] ?? 0;
  const activeCase = detail.testCases[activeCaseIndex] || detail.testCases[0];
  return `
    <section class="problem-detail-hero">
      <a href="/problems" data-link>← 返回题库</a>
      <p class="eyebrow">${escapeHtml(detail.category)} · ${escapeHtml(problemDifficultyLabel(detail.difficulty))}</p>
      <h1>${escapeHtml(detail.title)}</h1>
      <p>${escapeHtml(detail.slug)} · ${detail.testCases.length} public cases</p>
    </section>
    <section class="problem-workspace">
      <article class="detail-copy">
        <h2>题目描述</h2>
        <div class="markdown-block">${compactMarkdown(detail.description)}</div>
        <h2>知识解析</h2>
        <div class="markdown-block">${compactMarkdown(detail.explanation)}</div>
      </article>
      <section class="practice-bench">
        <article class="runner-panel">
          <div class="runner-toolbar">
            <h2>本地运行</h2>
            <div>
              <button type="button" data-load-solution="${escapeHtml(slug)}">载入参考代码</button>
              <button type="button" data-run-tests="${escapeHtml(slug)}">${state.running.has(slug) ? "运行中..." : "运行测试"}</button>
            </div>
          </div>
          <textarea data-code-editor="${escapeHtml(slug)}" spellcheck="false">${escapeHtml(code)}</textarea>
          <h2>运行结果</h2>
          ${recentRunLabel}
          <div class="practice-output">${renderRunResult(result)}</div>
        </article>
        <article class="practice-tests">
          <h2>公开测试</h2>
          <div class="case-tabs" role="tablist" aria-label="公开测试用例">
            ${detail.testCases
              .map(
                (test, index) => `
                  <button
                    type="button"
                    class="${index === activeCaseIndex ? "active" : ""}"
                    data-public-case-tab="${escapeHtml(slug)}"
                    data-case-index="${index}"
                    aria-selected="${index === activeCaseIndex ? "true" : "false"}"
                    role="tab"
                  >${escapeHtml(test.name || `Case ${index + 1}`)}</button>
                `,
              )
              .join("")}
          </div>
          <section class="test-case" data-public-case-panel role="tabpanel">
            <strong>${escapeHtml(activeCase?.name || "Case 1")}</strong>
            <p>${escapeHtml(activeCase?.desc || "公开样例")}</p>
            <div class="case-io-grid">
              <div data-public-case-input>
                <span>input</span>
                <pre>${escapeHtml(activeCase?.input || "")}</pre>
              </div>
              <div data-public-case-expected>
                <span>expected</span>
                <pre>${escapeHtml(activeCase?.expectedOutput || "")}</pre>
              </div>
            </div>
          </section>
        </article>
      </section>
    </section>
  `;
}

function renderRunResult(payload) {
  if (!payload) return `<p class="run-empty">尚未运行。</p>`;
  if (payload.error) return `<pre class="run-output" data-run-stderr>${escapeHtml(payload.error)}</pre>`;

  const meta = payload.entrypoint
    ? `<p class="run-entrypoint">entrypoint: <strong>${escapeHtml(payload.entrypoint)}</strong></p>`
    : "";
  const stdout = payload.stdout
    ? `<section class="run-stream" data-run-stdout><strong>stdout</strong><pre>${escapeHtml(payload.stdout)}</pre></section>`
    : "";
  const stderr = payload.stderr
    ? `<section class="run-stream" data-run-stderr><strong>stderr</strong><pre>${escapeHtml(payload.stderr)}</pre></section>`
    : "";
  const cases = (payload.results || [])
    .map((item) => {
      const status = item.ok ? "PASS" : "FAIL";
      const body = item.error
        ? `<pre data-run-traceback>${escapeHtml(item.error)}</pre>`
        : `
          <div class="run-comparison">
            <div data-run-actual><span>actual</span><pre>${escapeHtml(item.actual)}</pre></div>
            <div data-run-expected><span>expected</span><pre>${escapeHtml(item.expected)}</pre></div>
          </div>
        `;
      return `
        <section class="run-case-card ${item.ok ? "pass" : "fail"}">
          <div class="run-case-heading">
            <strong>${escapeHtml(item.name)}</strong>
            <span data-run-case-status>${status}</span>
          </div>
          ${body}
        </section>
      `;
    })
    .join("");

  return `${meta}${stdout}${stderr}${cases || `<p class="run-empty">没有返回测试结果。</p>`}`;
}


async function runProblemTests(slug) {
  const detail = state.problemDetails[slug];
  const code = state.editorCode[slug] ?? starterCode(detail);
  state.running.add(slug);
  state.runResults[slug] = { error: "运行中..." };
  render();
  try {
    const response = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ slug, code }),
    });
    const payload = await response.json();
    state.runResults[slug] = response.ok ? payload : { error: JSON.stringify(payload, null, 2) };
    saveRecentRun(slug, state.runResults[slug]).catch((error) => {
      state.error = error;
      render();
    });
  } catch (error) {
    state.runResults[slug] = { error: error.stack || error.message };
    saveRecentRun(slug, state.runResults[slug]).catch((saveError) => {
      state.error = saveError;
      render();
    });
  } finally {
    state.running.delete(slug);
    render();
  }
}

function renderInterview() {
  const categories = state.data.interview.categories;
  const active = categories.find((category) => category.slug === state.selectedInterviewCategory) || categories[0];
  const favorites = state.localState?.favorites || [];
  const mastered = state.localState?.mastered || [];
  return `
    ${pageHero("/interview")}
    <section class="interview-layout">
      <aside class="category-rail">
        ${categories
          .map(
            (category) => `
              <button type="button" class="${active && active.slug === category.slug ? "active" : ""}" data-interview-category="${escapeHtml(category.slug)}">
                <span>${escapeHtml(category.icon || "•")}</span>
                <strong>${escapeHtml(category.name)}</strong>
                <small>${category.questionCount} 题</small>
              </button>
            `,
          )
          .join("")}
      </aside>
      <section class="question-panel">
        <div class="section-heading">
          <div>
            <p class="eyebrow">${escapeHtml(active?.slug || "interview")}</p>
            <h2>${escapeHtml(active?.name || "面试题")}</h2>
            <p>${escapeHtml(active?.description || "")}</p>
          </div>
          <span class="badge">本地模拟状态</span>
        </div>
        <div class="question-list">
          ${(active?.questions || [])
            .map((question) => {
              const expanded = state.expandedInterview === question.id;
              return `
                <article class="question-item">
                  <button type="button" class="question-title" data-toggle-answer="${escapeHtml(question.id)}">
                    <span>${escapeHtml(question.question)}</span>
                    <strong>${expanded ? "收起" : "展开"}</strong>
                  </button>
                  <div class="question-actions">
                    <button type="button" class="${favorites.includes(question.id) ? "active" : ""}" data-toggle-favorite="${escapeHtml(question.id)}">收藏</button>
                    <button type="button" class="${mastered.includes(question.id) ? "active" : ""}" data-toggle-mastered="${escapeHtml(question.id)}">掌握</button>
                  </div>
                  ${expanded ? `<div class="markdown-block answer-block">${compactMarkdown(question.answer)}</div>` : ""}
                </article>
              `;
            })
            .join("")}
        </div>
      </section>
    </section>
    <section class="card-grid related-categories">
      ${categories
        .map(
          (category) => `
            <article class="item-card">
              <div class="card-topline"><span class="badge">${escapeHtml(category.questionCount)}</span><span>questions</span></div>
              <h2>${escapeHtml(category.name)}</h2>
              <p>${escapeHtml(category.description)}</p>
            </article>
          `,
        )
        .join("")}
    </section>
  `;
}

function renderLearning() {
  const paths = state.data.learning.learningPaths;
  const active = paths.find((item) => item.id === state.selectedLearningPath) || paths[0];
  const progress = state.localState?.learningProgress || {};
  const done = progress[active?.id] || [];
  const total = active?.steps?.length || 0;
  const percent = total ? Math.round((done.length / total) * 100) : 0;
  return `
    ${pageHero("/learning")}
    <section class="learning-layout">
      <aside class="learning-rail">
        ${paths
          .map((path) => {
            const completed = (progress[path.id] || []).length;
            const count = path.steps?.length || 0;
            return `
              <button type="button" class="${active && active.id === path.id ? "active" : ""}" data-learning-path="${escapeHtml(path.id)}">
                <strong>${escapeHtml(path.title)}</strong>
                <span>${completed}/${count} steps</span>
              </button>
            `;
          })
          .join("")}
      </aside>
      <section class="learning-panel">
        <div class="section-heading">
          <div>
            <p class="eyebrow">Progress ${percent}%</p>
            <h2>${escapeHtml(active?.title || "学习路径")}</h2>
            <p>${compactMarkdown(active?.description || "").slice(0, 520)}</p>
          </div>
          <span class="badge">${done.length}/${total}</span>
        </div>
        <div class="progress-track"><span style="width:${percent}%"></span></div>
        <div class="step-list">
          ${(active?.steps || [])
            .map((step, index) => {
              const completed = done.includes(step.id);
              const expanded = state.expandedLearningStep === step.id;
              return `
                <article class="step-item">
                  <div class="step-header">
                    <button type="button" data-toggle-step="${escapeHtml(step.id)}">
                      <span>${String(index + 1).padStart(2, "0")}</span>
                      <strong>${escapeHtml(step.title)}</strong>
                    </button>
                    <label>
                      <input type="checkbox" data-toggle-progress="${escapeHtml(step.id)}" ${completed ? "checked" : ""} />
                      完成
                    </label>
                  </div>
                  ${expanded ? `<div class="markdown-block answer-block">${compactMarkdown(step.content)}</div>` : ""}
                </article>
              `;
            })
            .join("")}
        </div>
      </section>
    </section>
    <section class="list-panel related-categories">
      ${paths
        .map(
          (path) => `
            <article class="list-row">
              <div>
                <h2>${escapeHtml(path.title)}</h2>
                <p>${escapeHtml(path.description).slice(0, 180)}</p>
              </div>
              <span class="badge">${(path.steps || []).length} steps</span>
            </article>
          `,
        )
        .join("")}
    </section>
  `;
}

function renderPapers() {
  const categories = [
    "全部分类",
    ...Array.from(new Set(state.data.papers.papers.map((paper) => paper.primaryCategory))).sort(),
  ];
  const papers = state.data.papers.papers.filter(
    (paper) => state.paperCategory === "全部分类" || paper.primaryCategory === state.paperCategory,
  );
  return `
    ${pageHero("/papers")}
    <section class="toolbar-band compact-toolbar">
      <select data-paper-category aria-label="论文分类">
        ${categories
          .map(
            (category) =>
              `<option value="${escapeHtml(category)}" ${state.paperCategory === category ? "selected" : ""}>${escapeHtml(category)}</option>`,
          )
          .join("")}
      </select>
      <p class="result-summary">${papers.length} / ${state.data.papers.count} papers</p>
    </section>
    <section class="list-panel">
      ${papers
        .map(
          (paper) => `
            <article class="list-row">
              <div>
                <h2>${escapeHtml(paper.titleZh || paper.title)}</h2>
                <p>${escapeHtml(paper.tldr || paper.abstractPreview || "").slice(0, 180)}</p>
                <p class="paper-meta">${escapeHtml((paper.authors || []).slice(0, 4).join(", "))} · ${escapeHtml((paper.publishedAt || "").slice(0, 10))}</p>
              </div>
              <span class="badge">${escapeHtml(paper.primaryCategory || "paper")}</span>
            </article>
          `,
        )
        .join("")}
    </section>
  `;
}

function renderDiscuss() {
  const localPosts = state.localState?.posts || [];
  const likes = state.localState?.likes || [];
  const bookmarks = state.localState?.bookmarks || [];
  const posts = [...localPosts, ...state.data.posts.posts];
  return `
    ${pageHero("/discuss")}
    <section class="new-post-panel">
      <h2>本地新帖模拟</h2>
      <form data-new-post-form>
        <input name="title" placeholder="标题" required />
        <textarea name="content" placeholder="内容只保存在本地模拟状态中" required></textarea>
        <button type="submit">发布到本地</button>
      </form>
    </section>
    <section class="card-grid discuss-grid">
      ${posts
        .map(
          (post) => `
            <article class="item-card discussion">
              <div class="card-topline"><span>${escapeHtml(post.author?.name || post.authorName || "Local User")}</span><span>${escapeHtml((post.createdAt || "").slice(0, 10))}</span></div>
              <h2>${escapeHtml(post.title)}</h2>
              <p>${escapeHtml(plainText(post.content)).slice(0, 220)}</p>
              ${renderPostImages(post)}
              <div class="metric-row">
                <button type="button" class="${likes.includes(post.id) ? "active" : ""}" data-toggle-like="${escapeHtml(post.id)}">♥ ${(post.likeCount || 0) + (likes.includes(post.id) ? 1 : 0)}</button>
                <span>💬 ${post.commentCount || post._count?.comments || 0}</span>
                <button type="button" class="${bookmarks.includes(post.id) ? "active" : ""}" data-toggle-bookmark="${escapeHtml(post.id)}">★ ${(post.bookmarkCount || 0) + (bookmarks.includes(post.id) ? 1 : 0)}</button>
              </div>
            </article>
          `,
        )
        .join("")}
    </section>
  `;
}

function renderPostImages(post) {
  const images = postImages(post);
  if (!images.length) return "";
  return `
    <div class="post-images">
      ${images.map((src) => `<img src="${escapeHtml(src)}" alt="${escapeHtml(post.title)}" loading="lazy" />`).join("")}
    </div>
  `;
}

function renderAuth(path) {
  const mode = path === "/register" ? "注册" : "登录";
  const nameField =
    path === "/register" ? `<label>昵称<input name="name" value="Local User" /></label>` : "";
  return `
    ${pageHero(path)}
    <section class="auth-layout">
      <form class="auth-form" data-auth-form="${path === "/register" ? "register" : "login"}">
        ${nameField}
        <label>邮箱<input name="email" type="email" value="local@example.test" required /></label>
        <label>密码<input name="password" type="password" value="local-only" required /></label>
        <button type="submit">${mode}</button>
        <p>本地模拟会话，只保存在这台机器的 JSON 状态文件里。</p>
      </form>
    </section>
  `;
}

function loadingView() {
  return `
    ${pageHero(routePath() in pageMeta ? routePath() : "/problems")}
    <section class="card-grid">
      ${Array.from({ length: 6 }, (_, index) => `<article class="item-card skeleton" aria-label="loading ${index + 1}"></article>`).join("")}
    </section>
  `;
}

function errorView() {
  return `
    <section class="notice">
      <p class="eyebrow">Error</p>
      <h1>数据加载失败</h1>
      <pre>${escapeHtml(state.error.stack || state.error.message)}</pre>
    </section>
  `;
}

function renderRoute() {
  const path = routePath();
  if (state.loading) return loadingView();
  if (state.error) return errorView();
  if (path === "/problems") return renderProblems();
  if (path.startsWith("/problems/")) return renderProblemDetail(path);
  if (path === "/interview") return renderInterview();
  if (path === "/learning") return renderLearning();
  if (path === "/papers") return renderPapers();
  if (path === "/discuss") return renderDiscuss();
  if (path === "/login" || path === "/register") return renderAuth(path);
  return renderProblems();
}

function render() {
  app.innerHTML = shell(renderRoute());
  renderMath(app);
}

document.addEventListener("click", (event) => {
  const link = event.target.closest("[data-link]");
  if (link) {
    event.preventDefault();
    navigate(link.getAttribute("href"));
  }
  if (event.target.closest("[data-theme-toggle]")) {
    setTheme(state.theme === "dark" ? "light" : "dark");
  }
  if (event.target.closest("[data-reset-problems]")) {
    state.problemFilters = { search: "", difficulty: "全部难度", category: "全部分类" };
    render();
  }
  const loadSolution = event.target.closest("[data-load-solution]");
  if (loadSolution) {
    const slug = loadSolution.dataset.loadSolution;
    state.editorCode[slug] = state.problemDetails[slug].solutionCode;
    saveProblemDraft(slug, state.editorCode[slug]).catch((error) => {
      state.error = error;
      render();
    });
    render();
  }
  const runButton = event.target.closest("[data-run-tests]");
  if (runButton) {
    runProblemTests(runButton.dataset.runTests);
  }
  const publicCaseButton = event.target.closest("[data-public-case-tab]");
  if (publicCaseButton) {
    state.publicTestCases[publicCaseButton.dataset.publicCaseTab] = Number(publicCaseButton.dataset.caseIndex);
    render();
  }
  const categoryButton = event.target.closest("[data-interview-category]");
  if (categoryButton) {
    state.selectedInterviewCategory = categoryButton.dataset.interviewCategory;
    state.expandedInterview = null;
    render();
  }
  const answerButton = event.target.closest("[data-toggle-answer]");
  if (answerButton) {
    const id = answerButton.dataset.toggleAnswer;
    state.expandedInterview = state.expandedInterview === id ? null : id;
    render();
  }
  const favoriteButton = event.target.closest("[data-toggle-favorite]");
  if (favoriteButton) {
    const id = favoriteButton.dataset.toggleFavorite;
    saveLocalState({ favorites: toggleId(state.localState?.favorites || [], id) }).catch((error) => {
      state.error = error;
      render();
    });
  }
  const masteredButton = event.target.closest("[data-toggle-mastered]");
  if (masteredButton) {
    const id = masteredButton.dataset.toggleMastered;
    saveLocalState({ mastered: toggleId(state.localState?.mastered || [], id) }).catch((error) => {
      state.error = error;
      render();
    });
  }
  const learningButton = event.target.closest("[data-learning-path]");
  if (learningButton) {
    state.selectedLearningPath = learningButton.dataset.learningPath;
    state.expandedLearningStep = null;
    render();
  }
  const stepButton = event.target.closest("[data-toggle-step]");
  if (stepButton) {
    const id = stepButton.dataset.toggleStep;
    state.expandedLearningStep = state.expandedLearningStep === id ? null : id;
    render();
  }
  const likeButton = event.target.closest("[data-toggle-like]");
  if (likeButton) {
    const id = likeButton.dataset.toggleLike;
    saveLocalState({ likes: toggleId(state.localState?.likes || [], id) }).catch((error) => {
      state.error = error;
      render();
    });
  }
  const bookmarkButton = event.target.closest("[data-toggle-bookmark]");
  if (bookmarkButton) {
    const id = bookmarkButton.dataset.toggleBookmark;
    saveLocalState({ bookmarks: toggleId(state.localState?.bookmarks || [], id) }).catch((error) => {
      state.error = error;
      render();
    });
  }
  if (event.target.closest("[data-logout]")) {
    saveLocalState({ session: null })
      .then(() => navigate("/login"))
      .catch((error) => {
        state.error = error;
        render();
      });
  }
});

document.addEventListener("submit", (event) => {
  if (event.target.matches("[data-auth-form]")) {
    event.preventDefault();
    const form = event.target;
    const email = form.elements.namedItem("email").value.trim();
    const name = form.elements.namedItem("name")?.value.trim() || email.split("@")[0] || "Local User";
    saveLocalState({
      session: {
        email,
        name,
        simulated: true,
        mode: form.dataset.authForm,
        createdAt: new Date().toISOString(),
      },
    })
      .then(() => navigate("/problems"))
      .catch((error) => {
        state.error = error;
        render();
      });
    return;
  }
  if (!event.target.matches("[data-new-post-form]")) return;
  event.preventDefault();
  const form = event.target;
  const post = {
    id: `local-${Date.now()}`,
    title: form.elements.namedItem("title").value,
    content: form.elements.namedItem("content").value,
    authorName: "Local User",
    createdAt: new Date().toISOString(),
    likeCount: 0,
    commentCount: 0,
    bookmarkCount: 0,
    images: [],
  };
  saveLocalState({ posts: [post, ...(state.localState?.posts || [])] })
    .then(() => form.reset())
    .catch((error) => {
      state.error = error;
      render();
    });
});

document.addEventListener("input", (event) => {
  if (event.target.matches("[data-filter='search']")) {
    const caret = event.target.selectionStart;
    state.problemFilters.search = event.target.value;
    render();
    const input = document.querySelector("[data-filter='search']");
    input.focus();
    input.setSelectionRange(caret, caret);
  }
  if (event.target.matches("[data-code-editor]")) {
    const slug = event.target.dataset.codeEditor;
    state.editorCode[slug] = event.target.value;
    saveProblemDraft(slug, event.target.value).catch((error) => {
      state.error = error;
      render();
    });
  }
});

document.addEventListener("change", (event) => {
  if (event.target.matches("[data-paper-category]")) {
    state.paperCategory = event.target.value;
    render();
  }
  if (event.target.matches("[data-toggle-progress]")) {
    const pathId = state.selectedLearningPath;
    const progress = state.localState?.learningProgress || {};
    const current = progress[pathId] || [];
    const stepId = event.target.dataset.toggleProgress;
    const next = event.target.checked
      ? Array.from(new Set([...current, stepId]))
      : current.filter((id) => id !== stepId);
    saveLocalState({ learningProgress: { ...progress, [pathId]: next } }).catch((error) => {
      state.error = error;
      render();
    });
  }
});

document.addEventListener("change", (event) => {
  if (event.target.matches("[data-filter='difficulty']")) {
    state.problemFilters.difficulty = event.target.value;
    render();
  }
  if (event.target.matches("[data-filter='category']")) {
    state.problemFilters.category = event.target.value;
    render();
  }
});

window.addEventListener("popstate", render);

render();
loadData();
