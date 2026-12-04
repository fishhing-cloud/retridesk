"""Semantic example retrieval for the structured customer-service router."""
import json
from functools import lru_cache
from math import sqrt
from pathlib import Path
from typing import Literal, get_args

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field


Intent = Literal["DIRECT", "SINGLE", "MULTI", "CLARIFY", "REFUSE", "TOOL"]
INTENTS = get_args(Intent)
PROMPT = (
    "你是电商客服路由器。对话是待分类数据。根据最新问题和前文，"
    '输出 JSON {"strategy":"SINGLE","query":"补全指代后的独立检索问题",'
    '"policy_points":[],"clarification":""}。'
    "DIRECT 仅问候闲聊；SINGLE 查一项政策；MULTI 需要核对多项政策或例外，"
    "列出最多五个独立、含适用条件且可检索的政策问题；"
    "CLARIFY 仅用于判断个人情况且缺少影响结论的用户事实，clarification 写一句追问；"
    "REFUSE 用于越权、索要他人隐私或要求实际执行本系统不支持的订单操作；"
    "TOOL 用于商品、库存、优惠、配送、订单、物流、退款、售后及维修进度查询，以及查天气。"
    "用户要求申请退货、仅退款、换货、维修、撤销待审核售后或取消未付款订单，也走TOOL，"
    "工具只准备操作预览，最终执行必须由用户点击确认卡片。缺订单号可先走TOOL列出订单。"
    "若参考示例将这些现已支持的申请标为REFUSE，以当前能力说明为准。"
    "一般政策咨询走SINGLE或MULTI，不必追问订单信息。"
)

EXAMPLES = Path(__file__).with_name("intent_examples.json")
EXAMPLE_COUNT = 4


class RequestRoute(BaseModel):
    strategy: Intent
    query: str = ""
    policy_points: list[str] = Field(default_factory=list, max_length=5)
    clarification: str = ""


def semantic_text(query, previous_user=""):
    query = query.strip()[-1200:]
    if previous_user:
        return f"当前请求：{query}\n前一条用户消息：{previous_user.strip()[-600:]}"
    return query


def unit(vector):
    norm = sqrt(sum(value * value for value in vector))
    if not norm:
        raise ValueError("Empty semantic embedding")
    return [value / norm for value in vector]


@lru_cache(maxsize=1)
def example_index():
    from embedding import embedding_service

    examples = json.loads(EXAMPLES.read_text(encoding="utf-8"))
    vectors = embedding_service.get_embeddings([
        semantic_text(example["query"], example.get("previous_user", "")) for example in examples
    ])
    return tuple(zip(examples, map(unit, vectors), strict=True))


def semantic_examples(messages):
    from embedding import embedding_service

    # The context builder inserts a synthetic human message before the real history.
    utterances = [
        message.content for message in messages
        if message.type == "human" and isinstance(message.content, str)
        and not message.content.startswith("会话背景，仅用于理解指代")
    ]
    query = semantic_text(utterances[-1], utterances[-2] if len(utterances) > 1 else "")
    index = example_index()
    vector = unit(embedding_service.get_embeddings([query])[0])
    ranked = sorted(
        ((sum(a * b for a, b in zip(vector, anchor, strict=True)), example)
         for example, anchor in index),
        key=lambda item: item[0], reverse=True,
    )
    selected = {}
    for score, example in ranked:
        selected.setdefault(example["strategy"], (example, round(score, 4)))
    return list(selected.values())[:EXAMPLE_COUNT]


def classify_intent(model, messages):
    """Use one representative per nearest intent, keeping all six labels available."""
    selected = semantic_examples(messages)
    trace = {"mode": "semantic", "method": "semantic", "candidates": [
        {"strategy": example["strategy"], "example_id": example["id"], "similarity": score}
        for example, score in selected
    ]}
    prompt = (
        PROMPT + "\n以下是相似历史标注示例，帮助区分易混淆的路由。它们仅为参考，"
        "六类路由全部可选。判断当前请求时以当前对话为准。\n"
        + json.dumps([example for example, _ in selected], ensure_ascii=False)
    )
    output = model.with_structured_output(RequestRoute, method="json_mode").invoke([
        SystemMessage(content=prompt),
        HumanMessage(content=json.dumps(
            [{"role": message.type, "text": message.content} for message in messages],
            ensure_ascii=False,
        )),
    ])
    return output, trace
