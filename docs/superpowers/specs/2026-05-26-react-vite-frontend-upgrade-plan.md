# React/Vite 全站升级与题目详情 IDE 化

批准状态：用户已批准将本计划保存为文档并转换成 `issues/*.csv` 执行输入。

## Summary

- 将当前 `web/app.js` 单文件前端升级为 `React + Vite + Monaco Editor`。
- 保留现有 Python 标准库后端、API 路由和访问地址：`python3 app/server.py 8001` 后仍打开 `http://127.0.0.1:8001/problems/vit-patch`。
- Vite 源码放入新前端源码目录，构建产物提交到 `web/`，保证仓库拉取后 Python 服务可直接服务新版前端。
- 详情页按 C 方案做成更完整的 IDE 工作台：左侧题目/解析/答案/提交/讨论，中间编辑器，右侧或底部结果面板，桌面端三栏/可调整工作区，移动端 Tab 切换。

## Key Changes

- 新增前端工程：
  - `package.json`、`vite.config.*`、React 入口、组件目录、API client、状态 hooks。
  - 依赖：`react`、`react-dom`、`@vitejs/plugin-react`、`vite`、`@monaco-editor/react`、`lucide-react`、`markdown-it`、`katex`。
  - 样式继续用普通 CSS 和 CSS variables，不引入 Tailwind/shadcn。
- 保留后端接口不变：
  - `GET /api/problems`
  - `GET /api/problems/:slug`
  - `GET/POST /api/state`
  - `POST /api/run`
  - 其他数据接口保持原样。
- Python 静态服务保持 SPA fallback：
  - 仍从 `web/` 服务构建后的 `index.html` 和 assets。
  - 不把 Vite dev server 作为默认启动方式。
- 全站页面迁移到 React：
  - 题库、题目详情、面试、学习路径、论文、讨论、登录、注册都迁移。
  - 现有本地状态能力保留：主题、登录模拟、收藏、掌握、点赞、书签、新帖、学习进度、代码草稿、最近运行。
- 题目详情页重做：
  - 桌面端：全高工作台布局，左侧内容区，中间 Monaco 编辑器，右侧/底部测试与结果区。
  - 左侧 Tab：题目描述、知识解析、参考答案、提交记录、讨论。
  - 编辑器区：Python 语言、重置、格式化、载入参考代码、运行测试。
  - 测试区：公开测试用例、运行结果、错误输出、本地最近运行。
  - 移动端：用顶部 Tab 在题目、编辑器、结果之间切换，避免三栏挤压。

## Test Plan

- 新增/更新静态测试：
  - 断言 `package.json`、Vite 配置、React 入口存在。
  - 断言构建产物 `web/index.html` 引用 Vite assets，不再引用旧 `/app.js`。
  - 断言详情页组件包含 Monaco、题目 Tab、运行结果面板和公开测试用例入口。
- 保留后端测试：
  - `python3 -m unittest discover -s tests`
  - `python3 -m py_compile app/server.py app/judge.py scripts/fetch_llmforge_assets.py`
- 新增前端验证：
  - `npm install`
  - `npm run build`
  - `npm test` 如配置轻量测试；否则至少 `npm run build` 作为前端结构验证。
- 手工验收：
  - `python3 app/server.py 8001`
  - 打开 `/problems`、`/problems/vit-patch`、`/interview`、`/learning`、`/papers`、`/discuss`、`/login`。
  - 在 `/problems/vit-patch` 输入代码、保存草稿、载入参考代码、运行测试，刷新后状态仍在。

## Assumptions

- 采用 `React + Vite`，不是 Next.js。
- 采用 Monaco 编辑器，接受较大的前端依赖和构建产物。
- 不引入 Tailwind/shadcn，继续用普通 CSS 保持审查清晰。
- 提交 Vite 构建产物到 `web/`，保证 Python 服务开箱可用。
- 不改变现有 API 语义，不接入真实 LLMForge 登录、提交或 AI 服务。
