import ast
import contextlib
import importlib.util
import io
import json
import math
import pathlib
import subprocess
import sys
import tempfile
import textwrap


ROOT = pathlib.Path(__file__).resolve().parents[1]


RUNNER = r"""
import ast
import contextlib
import importlib.util
import io
import json
import math
import pathlib
import random
import sys
import traceback


def optional_import(name):
    try:
        return __import__(name)
    except ImportError:
        return None


torch = optional_import("torch")
np = optional_import("numpy")


def public_entrypoint(module):
    preferred = []
    for name, value in vars(module).items():
        if name.startswith("_"):
            continue
        if callable(value) and getattr(value, "__module__", None) == module.__name__:
            preferred.append((name, value))
    if not preferred:
        raise RuntimeError("没有找到可调用的函数或类")
    return preferred[0]


def eval_line(line):
    scope = {"math": math, "random": random, "torch": torch, "np": np, "numpy": np, "None": None}
    if torch is None and "torch." in line:
        raise RuntimeError("当前 Python 环境缺少 torch，无法执行该测试输入")
    if np is None and ("np." in line or "numpy." in line):
        raise RuntimeError("当前 Python 环境缺少 numpy，无法执行该测试输入")
    return eval(line, scope, {})


def parse_args(raw):
    lines = [line.strip() for line in raw.splitlines() if line.strip()]
    return [eval_line(line) for line in lines]


def to_plain(value):
    if hasattr(value, "detach") and callable(value.detach):
        value = value.detach()
    if hasattr(value, "cpu") and callable(value.cpu):
        value = value.cpu()
    if hasattr(value, "tolist") and callable(value.tolist):
        return value.tolist()
    if isinstance(value, tuple):
        return [to_plain(item) for item in value]
    if isinstance(value, list):
        return [to_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: to_plain(item) for key, item in value.items()}
    return value


def flatten(value):
    value = to_plain(value)
    if isinstance(value, list):
        out = []
        for item in value:
            out.extend(flatten(item))
        return out
    return [value]


def compact(value):
    value = to_plain(value)
    if isinstance(value, float):
        return round(value, 6)
    if isinstance(value, list):
        return [compact(item) for item in value]
    if isinstance(value, dict):
        return {key: compact(item) for key, item in value.items()}
    return value


def compare(actual, expected):
    expected = expected.strip()
    flat = flatten(actual)
    if expected.startswith("mean:"):
        want = float(expected.split(":", 1)[1])
        got = sum(float(x) for x in flat) / max(len(flat), 1)
        return abs(got - want) < 0.05, f"mean: {got:.6f}"
    if expected.startswith("std:"):
        want = float(expected.split(":", 1)[1])
        mean = sum(float(x) for x in flat) / max(len(flat), 1)
        got = (sum((float(x) - mean) ** 2 for x in flat) / max(len(flat), 1)) ** 0.5
        return abs(got - want) < 0.05, f"std: {got:.6f}"
    try:
        parsed = ast.literal_eval(expected)
    except Exception:
        return str(compact(actual)) == expected, str(compact(actual))
    got = flatten(actual)
    want = flatten(parsed)
    if len(got) != len(want):
        return False, json.dumps(compact(actual), ensure_ascii=False)
    for left, right in zip(got, want):
        if isinstance(left, (int, float)) and isinstance(right, (int, float)):
            if abs(float(left) - float(right)) > 1e-3:
                return False, json.dumps(compact(actual), ensure_ascii=False)
        elif left != right:
            return False, json.dumps(compact(actual), ensure_ascii=False)
    return True, json.dumps(compact(actual), ensure_ascii=False)


def run_case(entry, args):
    name, target = entry
    if isinstance(target, type):
        if args and args[-1] is not None and not isinstance(args[-1], (int, float, str, bool)):
            instance = target(*args[:-1])
            return instance(args[-1])
        return target(*[arg for arg in args if arg is not None])
    return target(*args)


def main():
    payload_path = pathlib.Path(sys.argv[1])
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    code_path = payload_path.with_name("submission.py")
    code_path.write_text(payload["code"], encoding="utf-8")

    spec = importlib.util.spec_from_file_location("submission", code_path)
    module = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()) as stdout:
        spec.loader.exec_module(module)
    entry = public_entrypoint(module)

    results = []
    for case in payload["testCases"]:
        try:
            args = parse_args(case["input"])
            actual = run_case(entry, args)
            ok, rendered = compare(actual, case.get("expectedOutput") or "")
            results.append({"name": case["name"], "ok": ok, "actual": rendered, "expected": case.get("expectedOutput") or ""})
        except Exception:
            results.append({"name": case["name"], "ok": False, "error": traceback.format_exc()})

    print(json.dumps({"entrypoint": entry[0], "stdout": stdout.getvalue(), "results": results}, ensure_ascii=False))


if __name__ == "__main__":
    main()
"""


def run_submission(code, test_cases, timeout=10):
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp)
        payload_path = tmp_path / "payload.json"
        payload_path.write_text(
            json.dumps({"code": code, "testCases": test_cases}, ensure_ascii=False),
            encoding="utf-8",
        )
        runner_path = tmp_path / "runner.py"
        runner_path.write_text(RUNNER, encoding="utf-8")

        completed = subprocess.run(
            [sys.executable, str(runner_path), str(payload_path)],
            cwd=tmp,
            text=True,
            capture_output=True,
            timeout=timeout,
            check=False,
        )

    if completed.returncode != 0:
        return {
            "ok": False,
            "stdout": completed.stdout,
            "stderr": completed.stderr,
            "results": [],
        }

    return json.loads(completed.stdout)
