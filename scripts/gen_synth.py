"""TinyAgent 合成语料生成器：工具调用语法 + 多步 agent 对话（纯程序化，无需 GPU/API）。

三个数据源混合（与 fc-ft 微调项目同一文本格式，xlam_format 逐字节复用）：
1. xlam-60k 真实样本渲染成文本（单轮）
2. 程序化多步 agent 对话：query -> 调用 -> <tool_result> 观察 -> 再调用 -> ... -> final
   （观察由参数值模板化伪造，教"读观察再行动"的语法结构）
3. 中英混合查询（英文取自 xlam 真实 query，中文来自模板）

用法（GPU 机器，CPU 即可，几分钟）：
    ~/venv_fc_train/bin/python gen_synth.py \
        --xlam ~/fc-ft/data/raw/xlam_function_calling_60k.json \
        --out corpus/synth.txt --n-dialogs 600000 --seed 7
"""

import argparse
import json
import random
from pathlib import Path

from xlam_format import SYSTEM_PROMPT, build_user_message, format_answer, xlam_tools_to_bfcl_style

TOOL_RESULT_TAG = "<tool_result>"
# 统一用 lambda 生成观察，避免 str.format 对花括号 JSON 的转义地狱
OBS_MAKERS = [
    lambda key, val, rng: json.dumps({"status": "success", "results": [{key: val}],
                                      "confidence": round(rng.random(), 2)}, ensure_ascii=False),
    lambda key, val, rng: json.dumps({"code": 200, "message": "ok", "data": {key: val}}, ensure_ascii=False),
    lambda key, val, rng: json.dumps({"result": [val], "count": 1,
                                      "timestamp": f"2026-{rng.randint(1,12):02d}-{rng.randint(1,28):02d}"
                                                   f"T10:{rng.randint(0,59):02d}:00Z"}, ensure_ascii=False),
]
ANSWER_TEMPLATES = [
    "查询完成：{key} = {val}。",
    "已获取结果：{val}（数据源 {tool}）。",
    "Result: {val}.",
    "根据 {tool} 返回，{key} 是 {val}。",
]
ZH_QUERY_TEMPLATES = [
    "帮我查一下{noun}的{attr}。",
    "{noun}的{attr}是多少？",
    "我想知道{noun}相关的{attr}，谢谢。",
    "查{noun}，重点是{attr}。",
]
NOUNS_ZH = ["北京", "上海", "特斯拉", "比特币", "周杰伦", "三体", "iPhone", "杭州", "腾讯", "高考"]
ATTRS_ZH = ["价格", "最新消息", "评分", "历史数据", "排名", "详情", "走势"]
VALS_EN = ["Beijing", "data", "query", "item", "42", "3.14", "done"]


def render_single(query: str, tools_raw, answers_raw, rng: random.Random) -> str:
    """xlam 原始记录（tools/answers 为 JSON 字符串）-> fc-ft 同款文本格式。"""
    tools = xlam_tools_to_bfcl_style(json.loads(tools_raw))
    user = build_user_message(query, tools)
    ans = format_answer(json.loads(answers_raw))
    return (f"<|system|>\n{SYSTEM_PROMPT}\n<|end|>\n"
            f"<|user|>\n{user}\n<|end|>\n"
            f"<|assistant|>\n{ans}\n<|end|>")


def synth_args(tool: dict, rng: random.Random, zh: bool) -> dict:
    # 池里工具是 bfcl 风格：parameters 为 JSON Schema（properties 是扁平参数表）
    params = tool.get("parameters", {})
    props = params.get("properties", params)  # 兼容两种风格
    args = {}
    for p, spec in props.items():
        if not isinstance(spec, dict):
            continue
        t = str(spec.get("type", "string")).lower()
        if t == "integer":
            args[p] = rng.randint(1, 100)
        elif t == "number":
            args[p] = round(rng.uniform(0, 10), 2)
        elif t == "boolean":
            args[p] = rng.choice([True, False])
        elif t == "array":
            args[p] = rng.sample(["a", "b", "c", 1, 2, 3], min(2, rng.randint(1, 3)))
        else:
            args[p] = rng.choice(NOUNS_ZH if zh else VALS_EN)
        if len(args) >= 3:
            break
    return args or {"q": rng.choice(NOUNS_ZH if zh else VALS_EN)}


def render_dialog(tools_flat: list, query: str, rng: random.Random, zh: bool) -> str:
    """程序化多步 agent 对话。tools_flat 为 bfcl 风格 schema 列表。"""
    steps = rng.randint(1, 4)
    chosen = rng.sample(tools_flat, min(steps, len(tools_flat)))
    parts = [
        f"<|system|>\n{SYSTEM_PROMPT}\n<|end|>",
        f"<|user|>\n{build_user_message(query, tools_flat)}\n<|end|>",
    ]
    for tool in chosen:
        args = synth_args(tool, rng, zh)
        call = json.dumps([{"name": tool["name"], "arguments": args}], ensure_ascii=False)
        parts.append(f"<|assistant|>\n{call}\n<|end|>")
        key = next(iter(args), "value")
        obs = OBS_MAKERS[rng.randrange(len(OBS_MAKERS))](key, args[key], rng)
        parts.append(f"<|user|>\n{TOOL_RESULT_TAG}\n{obs}\n<|end|>")
    final_t = ANSWER_TEMPLATES[rng.randrange(len(ANSWER_TEMPLATES))]
    key = next(iter(chosen[-1].get("parameters", {})), "value")
    val = args.get(key, rng.choice(NOUNS_ZH if zh else VALS_EN))
    parts.append(f"<|assistant|>\n{final_t.format(key=key, val=val, tool=chosen[-1]['name'])}\n<|end|>")
    return "\n".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--xlam", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-dialogs", type=int, default=600000)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    data = json.load(open(args.xlam, encoding="utf-8"))
    rng.shuffle(data)

    # 真实工具池（去重）
    pool, seen = [], set()
    for rec in data:
        for t in json.loads(rec["tools"]):
            key = json.dumps(t, ensure_ascii=False, sort_keys=True)
            if key not in seen:
                seen.add(key)
                pool.append(xlam_tools_to_bfcl_style([t])[0])
    print(f"[pool] {len(pool)} unique real tools")

    out = open(args.out, "w", encoding="utf-8")
    n = 0
    for rec in data:  # 1) 真实单轮，全量 60k
        out.write(render_single(rec["query"], rec["tools"], rec["answers"], rng) + "\n")
        n += 1
    for i in range(args.n_dialogs):  # 2) 程序化多轮，中英混合
        tools = rng.sample(pool, rng.randint(2, 6))
        if rng.random() < 0.35:
            query = rng.choice(ZH_QUERY_TEMPLATES).format(
                noun=rng.choice(NOUNS_ZH), attr=rng.choice(ATTRS_ZH))
            zh = True
        else:
            query = data[rng.randrange(len(data))]["query"]
            zh = False
        out.write(render_dialog(tools, query, rng, zh) + "\n")
        n += 1
        if (i + 1) % 100000 == 0:
            print(f"[gen] {i+1}/{args.n_dialogs}", flush=True)
    out.close()
    size = Path(args.out).stat().st_size
    print(f"[done] {n} samples, {size/1e6:.1f} MB -> {args.out}")


if __name__ == "__main__":
    main()
