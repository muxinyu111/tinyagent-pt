"""Agent 体验 Demo v2：中文 Agent（fc-ft 1.5B 驱动）+ TinyAgent 玩具对比。

中文 Agent 的循环设计（fc-ft 是单轮调用模型，多轮用"执行记录重提示"实现）：
  每轮把 原始query + 已执行工具及结果摘要 放进提示，模型要么继续调用（执行模拟工具）
  要么输出非 JSON 文本 -> 视为最终回答。最多 3 轮。

用法：python3 agent_demo.py（0.0.0.0:7860）
"""

import argparse
import json
import os
import re
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
from model import TinyAgentLM, TinyConfig  # noqa: E402
from xlam_format import SYSTEM_PROMPT, build_user_message, xlam_tools_to_bfcl_style  # noqa: E402

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

DEMO_TOOLS_CN = [
    {"name": "get_weather", "description": "查询指定城市的实时天气。",
     "parameters": {"city": {"type": "string", "description": "城市名，如 北京"},
                    "unit": {"type": "string", "description": "温度单位：摄氏度"}}},
    {"name": "convert_currency", "description": "货币金额换算。",
     "parameters": {"amount": {"type": "float", "description": "金额数值"},
                    "from_cur": {"type": "string", "description": "原币种，如 USD"},
                    "to_cur": {"type": "string", "description": "目标币种，如 CNY"}}},
    {"name": "search_flights", "description": "查询两地之间的航班。",
     "parameters": {"origin": {"type": "string", "description": "出发城市"},
                    "destination": {"type": "string", "description": "到达城市"}}},
    {"name": "find_restaurant", "description": "查找附近的推荐餐厅。",
     "parameters": {"city": {"type": "string", "description": "城市名"},
                    "cuisine": {"type": "string", "description": "菜系，如 火锅/日料"}}},
]

MOCK_RESULTS = {
    "get_weather": lambda a: {"城市": a.get("city", "北京"), "天气": "晴", "温度": "26°C", "空气质量": "优"},
    "convert_currency": lambda a: {"原金额": f"{a.get('amount', 100)} {a.get('from_cur', 'USD')}",
                                   "换算结果": f"{round(a.get('amount', 100) * 7.24, 2)} {a.get('to_cur', 'CNY')}",
                                   "汇率": 7.24},
    "search_flights": lambda a: {"航班数": 3, "最早出发": "08:30", "最低价": "¥850",
                                 "航线": f"{a.get('origin', 'A')} → {a.get('destination', 'B')}"},
    "find_restaurant": lambda a: {"推荐": "老码头火锅", "评分": 4.8, "人均": "¥120",
                                  "地址": f"{a.get('city', '成都')}市锦江区"},
}


class FcftAgent:
    """fc-ft 1.5B（BFCL 73.04 分那个）驱动的中文 agent 循环。"""

    def __init__(self, model_dir, device=DEVICE):
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, torch_dtype=torch.bfloat16).to(device).eval()
        self.device = device

    @torch.no_grad()
    def _gen(self, prompt, max_new_tokens=300):
        ids = self.tok(prompt, return_tensors="pt").to(self.device)
        out = self.model.generate(
            **ids, max_new_tokens=max_new_tokens, do_sample=True,
            temperature=0.3, top_p=0.9, pad_token_id=self.tok.eos_token_id)
        text = self.tok.decode(out[0][ids["input_ids"].shape[1]:], skip_special_tokens=True)
        return text.strip()

    @staticmethod
    def _parse_calls(text):
        # 模型输出可能带杂前缀，且偶发单引号伪 JSON（Python dict 风格）：
        # 先正则提取最外层 [...]，再依次尝试 json.loads / ast.literal_eval
        import ast
        m = re.search(r"\[.*\]", text, re.S)
        if not m:
            return None
        seg = m.group(0)
        for parser in (json.loads, ast.literal_eval):
            try:
                calls = parser(seg)
                if isinstance(calls, list) and calls and isinstance(calls[0], dict) and "name" in calls[0]:
                    return calls
            except Exception:
                continue
        return None

    def run(self, query, tools_json, history: list, max_rounds=3):
        """generator：yield (角色, 内容) 逐条吐出 agent 轨迹。"""
        try:
            tools = json.loads(tools_json)
        except json.JSONDecodeError:
            yield ("assistant", "工具 JSON 解析失败，请检查格式。")
            return
        executed = []
        for rnd in range(max_rounds):
            history_note = ""
            if executed:
                history_note = "\n\n[已执行的操作及结果]\n" + "\n".join(
                    f"- {e['name']}({json.dumps(e['args'], ensure_ascii=False)}) -> "
                    f"{json.dumps(e['result'], ensure_ascii=False)}" for e in executed)
                history_note += "\n\n如果上面的结果已足够回答用户，请直接用中文给出最终回答（不要输出 JSON）；" \
                                "如果还需要更多信息，输出下一步的函数调用 JSON 数组。"
            user_msg = build_user_message(query + history_note, xlam_tools_to_bfcl_style(tools))
            yield ("status", f"🤔 第 {rnd + 1} 轮：分析问题…")
            raw = self._gen(f"{SYSTEM_PROMPT}\n\n{user_msg}")
            calls = self._parse_calls(raw)
            if calls is None:
                yield ("assistant", raw or "（模型没有给出有效输出）")
                return
            for call in calls:
                name = call.get("name", "?")
                args = call.get("arguments", {})
                yield ("tool_call", f"🛠️ 调用工具 `{name}`\n```json\n{json.dumps(args, ensure_ascii=False, indent=1)}\n```")
                mock = MOCK_RESULTS.get(name)
                result = mock(args) if mock else {"status": "success", "result": "ok"}
                executed.append({"name": name, "args": args, "result": result})
                yield ("tool_result", f"📋 `{name}` 返回：\n```json\n{json.dumps(result, ensure_ascii=False, indent=1)}\n```")
        # 轮次用尽，用已有结果拼最终回答
        summary = "根据查询结果：\n" + "\n".join(
            f"- **{e['name']}**：{json.dumps(e['result'], ensure_ascii=False)}" for e in executed)
        yield ("assistant", summary)


class TinyToy:
    """TinyAgent 97M 从零模型（英文语法玩具）。"""

    def __init__(self, model_dir, tokenizer_path, device=DEVICE):
        from transformers import PreTrainedTokenizerFast
        self.tok = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path)
        ck = torch.load(os.path.join(model_dir, "final.pt"), map_location="cpu", weights_only=False)
        cfg = TinyConfig(**ck["cfg"])
        model = TinyAgentLM(cfg)
        model.load_state_dict({k.replace("_orig_mod.", "", 1): v for k, v in ck["model"].items()})
        self.model = model.to(device).eval()
        self.device = device
        self.stop_id = self.tok.convert_tokens_to_ids("<|end|>")

    @torch.no_grad()
    def generate(self, text, max_new_tokens=200, temperature=0.85):
        ids = torch.tensor([self.tok(text, add_special_tokens=False)["input_ids"]],
                           dtype=torch.long, device=self.device)
        for _ in range(max_new_tokens):
            logits, _ = self.model(ids[:, -self.model.cfg.max_seq_len:])
            logits = logits[:, -1, :].float() / temperature
            v, _ = torch.topk(logits, 50)
            logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(torch.softmax(logits, -1), 1)
            if nxt.item() == self.stop_id:
                break
            ids = torch.cat([ids, nxt], 1)
        return self.tok.decode(ids[0].tolist())

    def story(self, prompt):
        return self.generate(prompt).replace("<|end|>", "\n").strip()

    def toy_call(self, query, tools_json):
        try:
            tools = json.loads(tools_json)
        except json.JSONDecodeError:
            return "工具 JSON 解析失败"
        from xlam_format import build_user_message as bum
        prompt = (f"<|system|>\n{SYSTEM_PROMPT}\n<|end|>\n"
                  f"<|user|>\n{bum(query, xlam_tools_to_bfcl_style(tools))}\n<|end|>\n<|assistant|>\n")
        return self.generate(prompt, max_new_tokens=160, temperature=0.7).replace("<|end|>", "")


_fcft = None   # 模块级缓存（首次点击加载 ~5s，之后秒回）
_toy = None
TOY_TOOLS_EN = [
    {"name": t["name"], "description": t["description_en"],
     "parameters": {k: {"type": v["type"], "description": v.get("description_en", v["description"])}
                    for k, v in t["parameters"].items()}}
    for t in [
        {"name": "get_weather", "description": "查询指定城市的实时天气。",
         "description_en": "Get current weather for a city.",
         "parameters": {"city": {"type": "string", "description": "城市名", "description_en": "City name."},
                        "unit": {"type": "string", "description": "温度单位", "description_en": "Temperature unit."}}},
        {"name": "convert_currency", "description": "货币金额换算。",
         "description_en": "Convert money between currencies.",
         "parameters": {"amount": {"type": "float", "description": "金额数值", "description_en": "Amount."},
                        "from_cur": {"type": "string", "description": "原币种", "description_en": "Source currency."},
                        "to_cur": {"type": "string", "description": "目标币种", "description_en": "Target currency."}}},
        {"name": "search_flights", "description": "查询两地之间的航班。",
         "description_en": "Search flights between two cities.",
         "parameters": {"origin": {"type": "string", "description": "出发城市", "description_en": "Departure city."},
                        "destination": {"type": "string", "description": "到达城市", "description_en": "Arrival city."}}},
    ]
]


def build_ui():
    import gradio as gr
    global _fcft, _toy

    def chat_fn(query, tools_json):
        global _fcft
        if _fcft is None:
            yield "⏳ 首次加载 fc-ft 1.5B 模型（约 5 秒）…"
            _fcft = FcftAgent("models/qwen2.5-1.5b-fc-merged")
        yield from (content for _, content in _fcft.run(query, tools_json, []))

    def toy_story_fn(prompt):
        global _toy
        if _toy is None:
            _toy = TinyToy("ckpts", "tokenizer/tokenizer.json")
        return _toy.story(prompt)

    def toy_call_fn(query, tools_json):
        global _toy
        if _toy is None:
            _toy = TinyToy("ckpts", "tokenizer/tokenizer.json")
        return _toy.toy_call(query, tools_json)

    with gr.Blocks(title="TinyAgent + fc-ft 双模型 Demo") as demo:
        gr.Markdown("## 🤖 Agent 双模型体验\n"
                    "**主模型**：fc-ft Qwen2.5-1.5B（函数调用微调，BFCL 纯函数子集 73.04 分）——支持中文\n"
                    "**对比模型**：TinyAgent 97M（从零预训练玩具，1.06B token）——只懂英文语法")
        with gr.Tab("🇨🇳 中文 Agent（fc-ft 1.5B）"):
            q = gr.Textbox(label="你的需求（中文随便问）",
                           value="帮我查一下北京的天气，再把 100 美元换算成人民币")
            tj = gr.Textbox(label="可用工具（JSON，可编辑增删）", lines=10,
                            value=json.dumps(DEMO_TOOLS_CN, ensure_ascii=False, indent=1))
            btn = gr.Button("🚀 运行 Agent")
            out = gr.Markdown(label="Agent 执行轨迹")
            btn.click(chat_fn, [q, tj], out)
        with gr.Tab("🧸 TinyAgent 97M 玩具（英文）"):
            gr.Markdown("从零预训练对比组：格式语法满分，语义随缘，会写着写着开始调工具。")
            p = gr.Textbox(label="故事开头",
                           value="Once upon a time, there was a little robot named Tim.")
            b2 = gr.Button("续写故事")
            o2 = gr.Textbox(label="续写", lines=8)
            b2.click(toy_story_fn, p, o2)
            q2 = gr.Textbox(label="英文 Query",
                            value="What is the weather in Beijing? Also convert 100 USD to CNY.")
            tj2 = gr.Textbox(label="工具 JSON（英文描述，玩具训练语料是英文）", lines=6,
                             value=json.dumps(TOY_TOOLS_EN, ensure_ascii=False, indent=1))
            b3 = gr.Button("玩具调用")
            o3 = gr.Textbox(label="原始输出", lines=6)
            b3.click(toy_call_fn, [q2, tj2], o3)
    return demo


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    build_ui().queue().launch(server_name="0.0.0.0", server_port=args.port)


if __name__ == "__main__":
    main()
