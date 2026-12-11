"""xlam (APIGen) 函数调用 SFT 格式定义 —— 训练与评测共用的唯一事实来源。

设计原则：
1. 工具以"扁平 dict + 标准 JSON Schema 参数"的形式嵌入 user 消息（不用 Qwen/OpenAI 的
   tool-call 模板），格式与 BFCL 数据中的 function docs 同构，评测侧无需转换。
2. 助手输出为裸 JSON 数组 [{"name": ..., "arguments": {...}}]，
   BFCL 默认 AST 解码器可直接解析（json 数组 → list[dict]），无需自定义解码。
3. system prompt / user 模板在训练（convert_xlam.py）和评测（bfcl handler）中
   必须逐字节一致 —— 改这里就两边同时改。

数据来源：Salesforce/xlam-function-calling-60k（APIGen，CC BY 4.0）
论文：arXiv:2406.18518
"""

import json

# ---------------------------------------------------------------------------
# 与 xLAM-fc-r 系列模型卡一致的指令（追加了我们自己的输出格式约定）
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are an expert in composing functions. You are given a question and a set of possible functions. "
    "Based on the question, you will need to make one or more function/tool calls to achieve the purpose.\n"
    "If none of the function can be used, point it out. If the given question lacks the required parameters, "
    "you will need to first extract the required parameters from the conversation, and then call the functions.\n"
    "If no function call is needed, you can reply directly with your answer.\n"
    "You should always format your output as a JSON array of function calls: "
    '[{"name": "<function_name>", "arguments": {<args: dict>}}]. '
    "If there are dependencies between calls, order the calls correctly in the array."
)

USER_TEMPLATE = """# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
{tools}
</tools>

# Query

{query}"""


def parse_xlam_type(raw_type: str) -> str:
    """xlam 的 Python 风格类型标注 -> JSON Schema 类型。

    实际分布（60k 全量统计）：'str', 'str, optional', 'int', 'List[int]',
    'Tuple[float, float]', 'Dict', 'Callable[[float], float]', 'set', ... 全部可映射。
    """
    t = str(raw_type).strip().lower()
    # 容器/函数类型先做前缀匹配（泛型内部可能含逗号，如 Callable[[float], float]）
    if t.startswith(("list", "tuple", "set")):
        return "array"
    if t.startswith("dict"):
        return "object"
    if t.startswith("callable"):
        return "string"
    base = t.split(",")[0].strip()  # 去掉 ", optional" / ", default='...'" 修饰
    if base in ("str", "string"):
        return "string"
    if base in ("int", "integer"):
        return "integer"
    if base in ("float", "number"):
        return "number"
    if base in ("bool", "boolean"):
        return "boolean"
    if base in ("any", ""):
        return "string"
    return None  # 未知类型：由调用方决定兜底策略，audit 里要统计


def xlam_params_to_json_schema(params: dict) -> dict:
    """xlam 扁平参数表 -> 标准 JSON Schema。

    xlam: {"param_name": {"type": "str|int|float|bool|List[...]|...",
                          "description": str, "required": bool, "default": any?}}
    out : {"type": "object",
           "properties": {"param_name": {"type": <json schema type>,
                                         "description": str, ["default": ...]}},
           ["required": [names]]}
    """
    properties = {}
    required = []
    for name, spec in params.items():
        if not isinstance(spec, dict):  # 脏数据兜底：只有描述字符串
            spec = {"type": "string", "description": str(spec)}
        prop = {"type": parse_xlam_type(spec.get("type", "string")) or "string",
                "description": spec.get("description", "")}
        if "default" in spec:
            prop["default"] = spec["default"]
        properties[name] = prop
        if spec.get("required"):
            required.append(name)
    schema = {"type": "object", "properties": properties}
    if required:
        schema["required"] = required
    return schema


def xlam_tools_to_bfcl_style(tools: list) -> list:
    """tools: xlam 扁平格式 list[dict(name, description, parameters)]
    -> list[dict(name, description, parameters=<json schema>)]（与 BFCL function docs 同构）
    """
    out = []
    for t in tools:
        out.append(
            {
                "name": t["name"],
                "description": t.get("description", ""),
                "parameters": xlam_params_to_json_schema(t.get("parameters", {}) or {}),
            }
        )
    return out


def render_tools_block(tools_bfcl_style: list) -> str:
    """每个工具压成单行 JSON，一行一个（省 token 且可读）。"""
    return "\n".join(json.dumps(t, ensure_ascii=False) for t in tools_bfcl_style)


def build_user_message(query: str, tools_bfcl_style: list) -> str:
    return USER_TEMPLATE.format(tools=render_tools_block(tools_bfcl_style), query=query)


def format_answer(answers: list) -> str:
    """ground-truth 调用列表 -> 助手输出字符串（裸 JSON 数组）。"""
    return json.dumps(answers, ensure_ascii=False)
