# LLMForge 本地复刻

本仓库是 LLMForge 公开站点的本地复刻版，覆盖题库、面试、学习路径、论文、讨论、登录和注册页面。题目详情页保留本地增强能力：查看公开测试、使用 Monaco 编辑器、载入参考代码并调用本地 runner。

## 生成资源

```bash
python3 scripts/fetch_llmforge_assets.py
```

会生成或刷新：

- `data/problems.json`：95 道题
- `solutions/*.py`：95 个参考解
- `data/interview.json`：面试分类和问题
- `data/learning_paths.json`：学习路径和步骤
- `data/papers.json`：论文列表
- `data/posts.json`：讨论帖
- `data/post_config.json`：讨论配置

脚本直接请求公开接口；如果上游失败，会暴露真实错误，不写静默兜底数据。


## 前端构建

React/Vite 源码在 `src/`，入口是根目录 `index.html`。Vite 构建产物提交在 `web/`，所以拉取仓库后可以直接用 Python 服务访问已构建页面，不需要默认启动 Vite dev server。

首次安装或依赖变化时运行：

```bash
npm install
```

修改 `src/` 后刷新提交产物：

```bash
npm run build
```

## 启动服务

```bash
python3 app/server.py 8001
```

打开 `http://127.0.0.1:8001/problems`。可访问：

- `/problems`
- `/problems/:slug`
- `/interview`
- `/learning`
- `/papers`
- `/discuss`
- `/login`
- `/register`

后端只使用 Python 标准库。SPA 路由刷新会回退到 `web/index.html`。

## 本地模拟状态

登录、注册、收藏、掌握、点赞、书签、新帖和学习进度都是本地模拟状态，经 `/api/state` 写入 `data/local_state.json`。该文件是运行态产物，不需要提交；它不连接真实 LLMForge 账号，也不会保存密码。

## 验证

```bash
python3 -m unittest discover -s tests
python3 -m py_compile app/server.py app/judge.py scripts/fetch_llmforge_assets.py
npm run build
npm test
npm run test:e2e
python3 scripts/fetch_llmforge_assets.py
```

证据等级说明：

- `python3 -m unittest discover -s tests` 覆盖 Python API、静态合同和 Node 合同测试。
- `npm test` 是 Python unittest 的 npm 包装命令，不是独立前端测试 runner。
- `npm run build` 验证 Vite 能生成提交到 `web/` 的浏览器资产。
- `npm run test:e2e` 才运行 Playwright 浏览器测试，覆盖 `/problems/vit-patch` 的 IDE 交互和移动端 workspace tab。
- 截图只能作为人工辅助证据；自动验收以提交的 Playwright 测试为准。

如果当前环境缺少 `torch`，题目运行结果会直接显示 `ModuleNotFoundError` 或缺依赖错误，这是预期行为，不会伪造通过结果。
