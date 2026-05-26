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
    title: "手撕代码题库",
    description: "按难度和方向浏览 95 道大模型工程核心题，详情页保留本地运行增强。",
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
    const [problems, interview, learning, papers, posts, postConfig] = await Promise.all([
      fetchJson("/api/problems"),
      fetchJson("/api/interview"),
      fetchJson("/api/learning-paths"),
      fetchJson("/api/papers"),
      fetchJson("/api/posts"),
      fetchJson("/api/posts/config"),
    ]);
    state.data = { problems, interview, learning, papers, posts, postConfig };
    state.error = null;
  } catch (error) {
    state.error = error;
  } finally {
    state.loading = false;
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
        <button class="icon-button" type="button" data-theme title="切换主题" aria-label="切换主题">
          ${state.theme === "dark" ? "☀" : "◐"}
        </button>
        <a class="ghost-link ${auth ? "active" : ""}" href="/login" data-link>登录</a>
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
  const difficulties = ["全部难度", "EASY", "MEDIUM", "HARD"];
  const categories = [
    "全部分类",
    ...Array.from(new Set(state.data.problems.problems.map((item) => item.category))).sort(),
  ];
  return `
    ${pageHero("/problems")}
    ${statStrip()}
    <section class="toolbar-band" data-problem-filters>
      <input type="search" data-filter="search" value="${escapeHtml(filters.search)}" placeholder="搜索题目、slug 或分类" aria-label="搜索题目" />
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
      <button type="button" data-reset-problems>重置</button>
    </section>
    <p class="result-summary">显示 ${items.length} / ${state.data.problems.count} 道题</p>
    <section class="problem-grid">
      ${
        items.length
          ? items
              .map(
                (item) => `
                  <a class="item-card problem-card" href="/problems/${item.slug}" data-link>
                    <div class="card-topline">
                      <span class="badge difficulty-${item.difficulty.toLowerCase()}">${escapeHtml(problemDifficultyLabel(item.difficulty))}</span>
                      <span>${escapeHtml(item.category)}</span>
                    </div>
                    <h2>${escapeHtml(item.title)}</h2>
                    <p>${escapeHtml(item.slug)} · ${item.testCaseCount} public cases</p>
                    <div class="problem-card-footer">
                      <span>本地公开测试</span>
                      <span>查看详情</span>
                    </div>
                  </a>
                `,
              )
              .join("")
          : `<article class="empty-state"><h2>没有匹配的题目</h2><p>换一个关键词，或重置筛选条件。</p></article>`
      }
    </section>
  `;
}

function renderProblemLanding(path) {
  const slug = path.split("/").filter(Boolean)[1];
  const problem = state.data.problems.problems.find((item) => item.slug === slug);
  if (!problem) {
    return `
      ${pageHero("/problems")}
      <section class="notice"><h1>题目不存在</h1><p>${escapeHtml(slug)}</p></section>
    `;
  }
  return `
    ${pageHero("/problems")}
    <section class="notice">
      <p class="eyebrow">${escapeHtml(problem.category)} · ${escapeHtml(problemDifficultyLabel(problem.difficulty))}</p>
      <h1>${escapeHtml(problem.title)}</h1>
      <p>${escapeHtml(problem.slug)} 已进入详情路由，完整本地 runner 会在下一步实现。</p>
    </section>
  `;
}

function renderInterview() {
  return `
    ${pageHero("/interview")}
    <section class="card-grid">
      ${state.data.interview.categories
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
  return `
    ${pageHero("/learning")}
    <section class="list-panel">
      ${state.data.learning.learningPaths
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
  return `
    ${pageHero("/papers")}
    <section class="list-panel">
      ${state.data.papers.papers
        .slice(0, 12)
        .map(
          (paper) => `
            <article class="list-row">
              <div>
                <h2>${escapeHtml(paper.titleZh || paper.title)}</h2>
                <p>${escapeHtml(paper.tldr || paper.abstractPreview || "").slice(0, 180)}</p>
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
  return `
    ${pageHero("/discuss")}
    <section class="card-grid">
      ${state.data.posts.posts
        .map(
          (post) => `
            <article class="item-card discussion">
              <div class="card-topline"><span>${escapeHtml(post.author?.name || "LLMForge")}</span><span>${escapeHtml(post.createdAt || "")}</span></div>
              <h2>${escapeHtml(post.title)}</h2>
              <p>${escapeHtml(post.content).replace(/&gt;|[#*_`]/g, "").slice(0, 220)}</p>
              <div class="metric-row"><span>♥ ${post.likeCount || 0}</span><span>💬 ${post.commentCount || 0}</span><span>★ ${post.bookmarkCount || 0}</span></div>
            </article>
          `,
        )
        .join("")}
    </section>
  `;
}

function renderAuth(path) {
  const mode = path === "/register" ? "注册" : "登录";
  return `
    ${pageHero(path)}
    <section class="auth-layout">
      <form class="auth-form">
        <label>邮箱<input type="email" value="local@example.test" /></label>
        <label>密码<input type="password" value="local-only" /></label>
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
  if (path.startsWith("/problems/")) return renderProblemLanding(path);
  if (path === "/interview") return renderInterview();
  if (path === "/learning") return renderLearning();
  if (path === "/papers") return renderPapers();
  if (path === "/discuss") return renderDiscuss();
  if (path === "/login" || path === "/register") return renderAuth(path);
  return renderProblems();
}

function render() {
  app.innerHTML = shell(renderRoute());
}

document.addEventListener("click", (event) => {
  const link = event.target.closest("[data-link]");
  if (link) {
    event.preventDefault();
    navigate(link.getAttribute("href"));
  }
  if (event.target.closest("[data-theme]")) {
    setTheme(state.theme === "dark" ? "light" : "dark");
  }
  if (event.target.closest("[data-reset-problems]")) {
    state.problemFilters = { search: "", difficulty: "全部难度", category: "全部分类" };
    render();
  }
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
