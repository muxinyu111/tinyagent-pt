# TinyAgent：从零预训练一个 97M 的工具调用小模型

不加载任何预训练权重，从随机初始化开始，在 1.06B token 混合语料上预训练一个 ~97M 参数的
llama 风格小模型（RoPE + RMSNorm + SwiGLU + tied embedding），语料中 ~30% 是程序化生成的
多步 agent 对话（工具调用 → 观察 → 下一步 → 最终回答）。单卡 RTX 4090 训练约 2 小时。

> 这是一个**教育/实验性质**的从零预训练项目：它学会的是 agent 的**语法结构**（合法的
> JSON 调用、多轮循环、观察跟随），不是世界知识。诚实的预期管理见下文。

## 结果速览

| 项 | 值 |
|---|---|
| 参数量 | 97M（12 层 / 768 hidden / 12 头 / 16k BPE 词表自训） |
| 语料 | TinyStories（英）+ 中文维基 + 100 万条合成工具对话（复用 xlam 3673 个真实工具 schema） |
| 训练 | 1.06B token · 16,242 步 · bf16 + torch.compile · 4090 上 2h |
| 最终 loss | 0.85~0.87 |

## 仓库结构

```
scripts/
├── model.py            # TinyAgentLM 模型定义（~100 行）
├── train.py            # 预训练器：memmap 数据 + bf16 autocast + cosine LR + 断点续训
├── gen_synth.py        # 合成多步 agent 对话生成器（种子确定性，可复现）
├── train_tokenizer.py  # 16k BPE 分词器训练
├── prep_corpus.py      # 流式 tokenize 打包（2.5B token 也不会撑爆内存）
├── extract_corpus.py   # parquet/txt 语料提取
├── merge_adapter.py    # （配套）LoRA 合并工具
├── xlam_format.py      # agent 文本格式定义（与 function-call-ft 项目逐字节一致）
├── patch_model_config.py / fcft_qwen.py  # BFCL 评测相关，见主项目
demo_tinyagent.py      # 交互 Demo：故事续写 + 工具调用循环
agent_demo.py          # 双模型 Agent Demo（fc-ft 1.5B 中文 Agent + TinyAgent 玩具对比）
orchestrate.sh         # GPU 机器全自动流水线（语料重建→训练→自动关机）
```

## 快速复现

```bash
# 1) 语料：TinyStories + 中文维基（ModelScope 镜像 34MB/s）+ 合成对话
python3 scripts/gen_synth.py --xlam <xlam.json> --out corpus/synth.txt --n-dialogs 400000 --seed 7
python3 scripts/train_tokenizer.py --inputs corpus/*.txt --vocab 16384 --out tokenizer/tokenizer.json
python3 scripts/prep_corpus.py --inputs corpus/synth.txt corpus/stories.txt corpus/zhwiki.txt \
    --tokenizer tokenizer/tokenizer.json --out corpus/train.bin

# 2) 预训练（4090 ~2h / 3080Ti ~4h；中断加 --resume）
python3 scripts/train.py --data corpus/train.bin --out ckpts \
    --seq-len 1024 --batch-size 32 --accum 2 --lr 3e-4 --tokens 1.4e9

# 3) Demo（工具调用循环 + 故事续写）
pip install gradio
python3 demo_tinyagent.py
```

完整的一键流水线（含自动关机）见 `orchestrate.sh`；迁移与恢复见各项目 README。

## 诚实的能力边界（实测）

- ✅ 工具调用**语法**：合法 JSON 数组、参数类型正确、多轮观察跟随
- ✅ TinyStories 风格英文续写
- ⚠️ 语义绑定弱（参数值常为模板占位词）——合成数据的参数值本就是模板生成的
- ⚠️ 写故事写到一半会"滑"进工具调用模式（训练分布使然）
- ❌ 事实问答、中文长文生成、推理

## 相关项目

**[function-call-ft]**：同一 agent 文本格式的正经微调项目——Qwen2.5-1.5B + APIGen 20k
LoRA SFT，BFCL v4 三组对照评测（基线/格式消融/微调），纯函数调用子集 **66.50% → 73.04%**。

## 引用

- 语料：TinyStories (Eldan & Krishnan 2023)、wikimedia/wikipedia (CC BY-SA)、
  工具 schema 池来自 Salesforce/xlam-function-calling-60k（APIGen，CC BY 4.0）
