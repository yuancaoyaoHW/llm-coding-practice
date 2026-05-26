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
