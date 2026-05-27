# 批量验证并修复全部参考代码测试

## Summary

- 目标：让 `/problems` 中 95 个问题的 `solutionFile` 参考代码都能通过各自 `testCases`。
- 当前探索结果：95 题都有参考解文件；用现有 `app.judge.run_submission` dry-run 后，14 题通过、81 题失败。
- 修复策略：逐题判因，不盲目重生成 expected；按根因修测试数据、参考解或判题器。

## Key Changes

- 新增/扩展批量回归测试：`tests/test_reference_solutions.py` 遍历 `data/problems.json` 所有题目，读取 `solutionFile` 并用 `run_submission` 校验所有公开用例。
- 失败分类后分批修复：
  - 随机输入未固定：在 test case input 中加 `torch.manual_seed(...)` / `random.seed(...)`，再按正确参考解输出更新 expected。
  - expected 与题目签名不一致：同步 expected、case desc、output schema，保持和题目描述一致。
  - 参考解错误：修 `solutions/*.py`，不改测试去迎合错误实现。
  - 判题器能力不足：只在多个题目需要同一能力时小改 `app/judge.py`，例如更好地比较 tuple/dict/字符串结构；错误仍应显式暴露。
- 每个根因批次单独提交，保持改动小、方便审查；不提交 `.superpowers/` 和 `data/local_state.json`。

## Execution Plan

- 先把 dry-run 脚本整理成可重复测试，输出失败 slug、失败 case、actual/expected 摘要和异常。
- 按失败模式分组处理，优先修明显数据问题，再处理参考解实现问题，最后考虑判题器通用增强。
- 每修一组：
  - 跑对应 slug 的参考解测试。
  - 跑完整 `python3 -m unittest discover -s tests`。
  - 必要时对代表题调用 `http://127.0.0.1:8001/api/run` 做服务级验证。
  - 提交一个小 commit。
- 最终跑完整 95 题批量测试，确认全绿。

## Test Plan

- `python3 -m unittest tests.test_reference_solutions`
- `python3 -m unittest discover -s tests`
- 对当前页面代表题（如 `topk-sampling`、已修过的 `rope`）用 `/api/run` 实测参考代码返回全 PASS。
- 若改到前端构建产物才运行 `npm run test:e2e -- tests/e2e/problem-detail.spec.js`；纯数据/后端判题修复不默认重建前端。

## Assumptions

- “测试并修复”表示最终目标是所有提交的参考解都能通过提交的测试用例。
- 不直接信任参考解或测试数据任一方；以题目描述、签名、参考解意图和判题行为共同判因。
- 批量测试约 1-2 分钟，正式实现时需要进度输出和单题超时，避免长时间静默。
