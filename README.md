# LLMForge 本地题库测试台

本仓库保存了 LLMForge 手撕代码题目清单、题目详情、参考代码和一个本地前后端测试台。

## 生成题库资源

```bash
python3 scripts/fetch_llmforge_assets.py
```

会生成：

- `data/problems.json`
- `solutions/*.py`

## 启动服务

```bash
python3 app/server.py
```

默认打开 `http://127.0.0.1:8000`。如果端口被占用，可以指定端口：

```bash
python3 app/server.py 8001
```

## 说明

- 后端只使用 Python 标准库。
- 测试运行会执行当前编辑器里的代码，并使用公开测试样例做比对。
- 大多数题目依赖 `torch`，当前环境如果没有安装 `torch`，运行结果会直接显示缺依赖报错。
