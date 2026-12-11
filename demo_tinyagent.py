"""TinyAgent 交互 Demo：故事续写 + 工具调用循环（含模拟工具执行）。

从零预训练的 ~97M 玩具模型（1.06B token：TinyStories + 中文 wiki + 合成 agent 对话）。
预期管理：工具调用「语法」是它最可能学会的；自然语言能力为玩具级。

用法（GPU 机器 /root/tinyagent-pt 下，或任意装了 torch+gradio 的机器）：
    pip install gradio
    python3 demo_tinyagent.py
    # FC_MODEL_DIR=ckpts 默认；--cpu 强制 CPU 推理
"""

import argparse
import json
import os
import random
import sys
import threading

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
from model import TinyAgentLM, TinyConfig  # noqa: E402
from xlam_format import SYSTEM_PROMPT, build_user_message, xlam_tools_to_bfcl_style  # noqa: E402

# 与训练语料一致的控制符号（分词器 special_tokens）
SPECIALS = ["<|system|>", "<|user|>", "<|assistant|>", "<|end|>", "<|tool_result|>"]

DEMO_TOOLS = [
    {"name": "get_weather", "description": "Get current weather for a city.",
     "parameters": {"city": {"type": "string", "description": "City name."},
                    "unit": {"type": "string", "description": "celsius or fahrenheit."}}},
    {"name": "convert_currency", "description": "Convert money between currencies.",
     "parameters": {"amount": {"type": "float", "description": "Amount."},
                    "from": {"type": "string", "description": "Source currency."},
                    "to": {"type": "string", "description": "Target currency."}}},
    {"name": "search_flights", "description": "Search flights between two cities.",
     "parameters": {"origin": {"type": "string", "description": "Departure city."},
                    "destination": {"type": "string", "description": "Arrival city."}}},
]


def load_model(model_dir: str, device: str):
    ck = torch.load(os.path.join(model_dir, "final.pt"), map_location="cpu", weights_only=False)
    cfg = TinyConfig(**{k: v for k, v in ck["cfg"].items()})
    model = TinyAgentLM(cfg)
    # torch.compile 保存的 state_dict 带 _orig_mod. 前缀，剥离后加载
    sd = {k.replace("_orig_mod.", "", 1): v for k, v in ck["model"].items()}
    model.load_state_dict(sd)
    model = model.to(device).eval()
    return model, cfg


@torch.no_grad()
def generate(model, cfg, ids, max_new_tokens=180, temperature=0.8, top_k=50,
             stop_id=None, device="cuda"):
    for _ in range(max_new_tokens):
        ctx = ids[:, -cfg.max_seq_len:]
        logits, _ = model(ctx)
        logits = logits[:, -1, :].float() / max(temperature, 1e-5)
        if top_k:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        probs = torch.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, 1)
        if stop_id is not None and nxt.item() == stop_id:
            break
        ids = torch.cat([ids, nxt], dim=1)
    return ids


class TinyAgentDemo:
    def __init__(self, model_dir: str, tokenizer_path: str, device: str):
        from transformers import PreTrainedTokenizerFast
        self.tok = PreTrainedTokenizerFast(tokenizer_file=tokenizer_path)
        self.model, self.cfg = load_model(model_dir, device)
        self.device = device
        self.stop_id = self.tok.convert_tokens_to_ids("<|end|>")
        if self.stop_id in (None, self.tok.unk_token_id):
            self.stop_id = None

    def _enc(self, text: str):
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        return torch.tensor([ids], dtype=torch.long, device=self.device)

    def _dec(self, ids) -> str:
        return self.tok.decode(ids[0].tolist(), skip_special_tokens=False)

    def story(self, prompt: str, max_new_tokens=200) -> str:
        """英文小故事续写（TinyStories 风格）。"""
        out = generate(self.model, self.cfg, self._enc(prompt),
                       max_new_tokens=max_new_tokens, temperature=0.9, device=self.device)
        return self._dec(out)

    def agent_call(self, query: str, tools_json: str, max_rounds=3) -> str:
        """工具调用循环：模型出调用 -> 模拟执行 -> 喂回观察 -> 继续 -> 最终答案。"""
        try:
            tools = json.loads(tools_json)
        except json.JSONDecodeError:
            return "工具 JSON 解析失败，请检查格式。"
        rng = random.Random(42)
        transcript = (
            f"<|system|>\n{SYSTEM_PROMPT}\n<|end|>\n"
            f"<|user|>\n{build_user_message(query, xlam_tools_to_bfcl_style(tools))}\n<|end|>\n"
        )
        trace = []
        for rnd in range(max_rounds):
            ids = self._enc(transcript + "<|assistant|>\n")
            out = generate(self.model, self.cfg, ids, max_new_tokens=160,
                           temperature=0.7, stop_id=self.stop_id, device=self.device)
            gen_text = self._dec(out)
            reply = gen_text.split("<|assistant|>\n")[-1]
            transcript += f"<|assistant|>\n{reply}\n<|end|>\n"
            trace.append(("模型输出", reply.strip() or "(空)"))
            # 解析调用；解析不到就视为最终回答，结束循环
            try:
                calls = json.loads(reply.strip().strip("`"))
                assert isinstance(calls, list) and calls and "name" in calls[0]
            except Exception:
                trace.append(("结束", "无法解析为函数调用，视为最终回答"))
                break
            # 模拟工具执行（demo 用伪造观察，不真实调用）
            tool = next((t for t in tools if t.get("name") == calls[0]["name"]), calls[0])
            obs = json.dumps({"status": "success", "result": rng.choice(
                ["sunny 26C", "128.50", "3 flights found", "done"])}, ensure_ascii=False)
            trace.append((f"模拟执行 {calls[0]['name']}", obs))
            transcript += f"<|user|>\n<|tool_result|>\n{obs}\n<|end|>\n"
        return "\n".join(f"【{k}】\n{v}" for k, v in trace)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("FC_MODEL_DIR", "ckpts"))
    ap.add_argument("--tokenizer", default="tokenizer/tokenizer.json")
    ap.add_argument("--cpu", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    device = "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"

    demo_obj = TinyAgentDemo(args.model_dir, args.tokenizer, device)
    import gradio as gr

    with gr.Blocks(title="TinyAgent (97M, 从零预训练)") as demo:
        gr.Markdown(
            "## TinyAgent Demo — 97M 参数，从零预训练 1.06B token\n"
            "**诚实预期**：工具调用「语法」是它最可能学会的；故事续写是玩具级英语；"
            "它没有世界知识，不回答事实问题。")
        with gr.Tab("工具调用循环"):
            q = gr.Textbox(label="用户 Query",
                           value="What is the weather in Beijing? Also convert 100 USD to CNY.")
            tj = gr.Textbox(label="工具定义（JSON 数组，可编辑）", lines=8,
                            value=json.dumps(DEMO_TOOLS, ensure_ascii=False, indent=1))
            btn = gr.Button("运行 agent 循环（含模拟工具执行）")
            out = gr.Textbox(label="执行轨迹", lines=16)
            btn.click(demo_obj.agent_call, [q, tj], out)
        with gr.Tab("故事续写"):
            p = gr.Textbox(label="英文故事开头（TinyStories 风格）",
                           value="Once upon a time, there was a little robot named Tim.")
            b2 = gr.Button("续写 ~200 token")
            o2 = gr.Textbox(label="续写结果", lines=10)
            b2.click(demo_obj.story, p, o2)
    demo.launch(server_name="0.0.0.0", server_port=args.port)


if __name__ == "__main__":
    main()
