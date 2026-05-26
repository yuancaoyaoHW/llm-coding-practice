# Weight Init Real Practice UI Plan

Approval status: approved by user request "[$mission-approved-doc] 将plan转换成csv" after the integrated plan was presented.

## Summary

Align `/problems/weight-init` with the real coding-practice experience shown in the target `https://llmforge.cn/problems/weight-init` screenshot. The primary goal is not to change the Kaiming solution or problem data, but to make the detail page behave like a usable practice bench: code editor first, test cases below, readable run feedback, and local state that preserves user work.

## Key Changes

- Practice layout: make the first viewport a coding bench with a code editor area above a bottom test-case panel. Keep the existing problem description and explanation, but move them below the practice surface so the first screen does not feel like a documentation page.
- Test cases: render `Case 1` and `Case 2` as tabs. Default to `Case 1`, showing input `torch.empty(256, 512)` and expected output `mean: -0.00025`.
- Run feedback: keep the existing local `/api/run` behavior, but show results by case with PASS/FAIL, actual output, expected output, stdout/stderr, and traceback. Missing `torch` must remain a visible real error, not a fake pass or fallback.
- Local state: preserve the user's draft code for the problem across refreshes and expose recent run state or public-case pass state when available.
- Documentation and tests: add static frontend coverage for the practice bench structure and add README notes only if needed for local PyTorch dependency clarity.

## Public Interfaces And Files

- Main files: `web/app.js`, `web/styles.css`, `tests/test_frontend_static.py`, and optionally `README.md`.
- Keep `data/problems.json` as the source of starter code and public test cases unless implementation discovers a mismatch with the target page.
- Keep `solutions/weight-init.py` unchanged unless verification shows it conflicts with the stated Kaiming initialization requirement.
- The submit button, if shown, is local-only and must not claim to submit to `llmforge.cn`.

## Validation

- Run `node --check web/app.js`.
- Run `python3 -m unittest discover -s tests`.
- Start the local server and open `/problems/weight-init` for manual UI validation when possible.
- Confirm the first viewport has code on top and test cases below, `Case 1` is selected by default, missing `torch` errors remain visible, and draft code survives refresh.

## Assumptions

- The target is real local practice UX plus screenshot visual alignment, not a full remote LLMForge submission system.
- Browser or Playwright validation may be unavailable in this environment; if so, record `validation_limited`, `manual_test`, or `risk` instead of overstating evidence.
- Each ordinary implementation issue should be independently verifiable and committed before moving to the next issue.
