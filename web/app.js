let problems = [];
let selected = null;

const state = {
  search: "",
  category: "全部",
};

const $ = (id) => document.getElementById(id);

function renderList() {
  const list = $("problem-list");
  const filtered = problems.filter((item) => {
    const text = `${item.title} ${item.slug} ${item.category}`.toLowerCase();
    return (
      text.includes(state.search.toLowerCase()) &&
      (state.category === "全部" || item.category === state.category)
    );
  });
  list.innerHTML = filtered
    .map(
      (item) => `
        <button class="problem ${selected && selected.slug === item.slug ? "active" : ""}" data-slug="${item.slug}">
          <div class="problem-title">${item.title}</div>
          <div class="problem-meta">${item.difficulty} · ${item.category} · ${item.testCaseCount} cases</div>
        </button>
      `,
    )
    .join("");
}

function renderProblem(problem) {
  selected = problem;
  $("title").textContent = problem.title;
  $("meta").textContent = `${problem.difficulty} · ${problem.category} · ${problem.sourceUrl}`;
  $("description").textContent = problem.description;
  $("explanation").textContent = problem.explanation;
  $("code").value = problem.solutionCode;
  $("tests").innerHTML = problem.testCases
    .map(
      (test) => `
        <div class="case">
          <strong>${test.name}</strong>
          <div>${test.desc || ""}</div>
          <pre>input:\n${test.input}\n\nexpected:\n${test.expectedOutput}</pre>
        </div>
      `,
    )
    .join("");
  $("result").textContent = "";
  renderList();
}

async function loadProblem(slug) {
  const response = await fetch(`/api/problems/${slug}`);
  if (!response.ok) throw new Error(await response.text());
  renderProblem(await response.json());
}

async function runTests() {
  if (!selected) return;
  $("result").textContent = "运行中...";
  const response = await fetch("/api/run", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ slug: selected.slug, code: $("code").value }),
  });
  const payload = await response.json();
  if (!response.ok) {
    $("result").textContent = JSON.stringify(payload, null, 2);
    return;
  }
  const lines = [];
  if (payload.entrypoint) lines.push(`entrypoint: ${payload.entrypoint}`);
  if (payload.stdout) lines.push(`stdout:\n${payload.stdout}`);
  if (payload.stderr) lines.push(`stderr:\n${payload.stderr}`);
  for (const item of payload.results || []) {
    lines.push(`${item.ok ? "PASS" : "FAIL"} ${item.name}`);
    if (item.error) {
      lines.push(item.error);
    } else {
      lines.push(`actual: ${item.actual}`);
      lines.push(`expected: ${item.expected}`);
    }
  }
  $("result").textContent = lines.join("\n");
}

async function init() {
  const response = await fetch("/api/problems");
  const payload = await response.json();
  problems = payload.problems;
  const categories = ["全部", ...Array.from(new Set(problems.map((item) => item.category))).sort()];
  $("category").innerHTML = categories.map((item) => `<option>${item}</option>`).join("");
  renderList();
  if (problems.length) await loadProblem(problems[0].slug);
}

$("search").addEventListener("input", (event) => {
  state.search = event.target.value;
  renderList();
});

$("category").addEventListener("change", (event) => {
  state.category = event.target.value;
  renderList();
});

$("problem-list").addEventListener("click", (event) => {
  const button = event.target.closest("[data-slug]");
  if (button) loadProblem(button.dataset.slug).catch((error) => ($("result").textContent = error.message));
});

$("load-solution").addEventListener("click", () => {
  if (selected) $("code").value = selected.solutionCode;
});

$("run").addEventListener("click", () => runTests().catch((error) => ($("result").textContent = error.stack)));

init().catch((error) => ($("result").textContent = error.stack));
