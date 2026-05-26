# LLMForge 全站本地复刻计划

批准状态：已批准
批准来源：用户在对话中选择“上一条方案（推荐）”作为 CSV 来源，并随后要求“[$mission-approved-doc] 不用落plan，先落成csv”。

## Summary
将当前本地“题目测试台”升级为一个外观和交互接近 https://llmforge.cn 的全站本地复刻版，覆盖首页导航中的主要公开页面，并保留本地代码运行测试能力。账号相关功能按“本地模拟”实现，不接真实用户系统。

## Key Changes
- 前端改为多页面 SPA：支持 /problems、/problems/:slug、/interview、/learning、/papers、/discuss、/login、/register 等路由。
- 视觉复刻目标站：顶部导航、Logo 区、亮/暗主题按钮、标题区、搜索筛选栏、卡片网格、统计提示、空状态、加载态、移动端响应式布局。
- /problems 页面改成目标站式题库列表：搜索、难度筛选、分类筛选、重置筛选、题目卡片、难度/分类标签、提交数/通过率等信息。
- /problems/:slug 页面保留本地增强：展示题目描述、知识解析、公开测试、参考代码、代码编辑器和“运行测试”结果。
- 新增其它公开页面：/interview、/learning、/papers、/discuss、/login、/register。
- 数据抓取脚本扩展：抓取并保存 problems、interview、learning paths、papers、posts 到本地 JSON。
- 后端接口扩展：新增 interview、learning-paths、papers、posts、本地模拟状态接口；保留 POST /api/run。
- 前端代码组织调整：把现在单个 web/app.js 拆成小模块或清晰分区，避免全站逻辑堆在一个长文件里。

## Test Plan
- 数据校验：题目仍为 95 条，参考代码仍为 95 个；面试题、学习路径、论文、讨论帖 JSON 可正常生成且字段非空。
- 后端校验：所有新增 GET 接口返回 200 和预期字段；本地模拟写入接口能保存并再次读取状态；POST /api/run 仍能返回运行结果；缺 torch 时继续直接显示错误。
- 前端校验：JS 语法检查通过；启动 python3 app/server.py 8001 后，主要路由刷新可访问；搜索、筛选、重置、详情跳转、答案展开、主题切换、登录模拟、收藏/点赞/掌握状态都可操作。
- 视觉验收：/problems 首屏结构与目标站一致：顶部导航、Problems eyebrow、手撕代码标题、描述、筛选栏、题目卡片网格。其它页面保持同一套 LLMForge 风格，而不是当前侧边栏测试台风格。

## Assumptions
- 复刻范围是公开站点体验，不做真实支付、后台管理、真实邮箱验证码、真实登录注册。
- 登录、收藏、点赞、发帖、学习进度使用本地模拟状态。
- 保留本地代码测试能力，这是相对原站的增强功能；视觉上放在题目详情页，不破坏 /problems 列表页的目标站外观。
- 目标站资源和公开 API 可能变化；生成脚本失败时直接显示错误，不写静默兜底。
