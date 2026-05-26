# React/Vite Frontend Upgrade Review

## REVIEW-01 - gaps_found

Same-model sub-agent review returned `gaps_found`.

Evidence accepted:

- React/Vite/Monaco migration is real in `package.json`, `vite.config.js`, `web/index.html`, and `src/pages.jsx`.
- Python server still serves committed `web/` assets through SPA fallback tests.
- Core React routes and Monaco problem detail workspace exist.

Gaps found:

- `npm test` is Python unittest via package script, not an independent frontend test runner; CSV/README evidence must distinguish that.
- `tests/test_frontend_static.py` still contains many old `web/app.js` assertions even though `/app.js` is no longer loaded by the Vite build, so those assertions are weak evidence for current React behavior.
- React page and workspace tests rely heavily on string markers rather than executable browser interactions.
- Monaco dynamic behavior, `/api/run`, draft persistence, recent run restoration, and mobile tab behavior need committed Playwright tests or equivalent reproducible artifacts.
- Markdown/KaTeX claims still lean on old `web/app.js` tests and CDN script presence; React rendering should be clarified and tested or the claims removed.
- Playwright screenshot evidence was recorded in CSV notes but not as committed, reproducible tests/artifacts.

Follow-up issues were appended to the CSV as FOLLOW-01 through FOLLOW-05, followed by REVIEW-02.

## REVIEW-02 - vision_met

Same-model sub-agent review was attempted (`019e64b5-23a4-7381-908c-35165cfd3127`) but returned `gaps_found` only because its shell/file-reading environment could not access repo files. This is recorded as `validation_limited:same-model sub-agent could not read files` and was followed by a local fallback evidence audit.

Fallback evidence audit:

- `python3 -m unittest discover -s tests` passed: 14 tests.
- `python3 -m py_compile app/server.py app/judge.py scripts/fetch_llmforge_assets.py` passed.
- `npm run build` passed and regenerated committed Vite assets; Vite reported only a chunk-size warning for the bundled React/Monaco/Markdown/KaTeX app.
- `npm run test:e2e -- tests/e2e/problem-detail.spec.js` passed: 2 Playwright tests covering IDE interaction, `/api/run`, and mobile workspace tab visibility.
- `tests/test_frontend_static.py` and `README.md` no longer contain `APP_JS` or `web/app.js` evidence paths.
- `src/pages.jsx` implements React `MarkdownBlock` through `markdown-it` and `katex/contrib/auto-render`; `tests/test_frontend_static.py` verifies that React path.
- `README.md` distinguishes Python unittest, `npm test` as wrapper, Vite build, Playwright e2e, and screenshots as auxiliary evidence.

Conclusion: `vision_met`. The original React/Vite/Monaco migration is real, Python still serves committed `web/` assets without Vite dev server, listed routes are React-rendered, local-state actions are preserved through `/api/state`, and the previous evidence-level gaps now have committed tests or explicit wording.
