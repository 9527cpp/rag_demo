"""
RAG Demo — Minimax (Anthropic 兼容接口) + Chroma + sentence-transformers
==========================================================================
安装依赖:
    pip install anthropic chromadb sentence-transformers

运行前设置环境变量:
    export MINIMAX_API_KEY="你的 Minimax API Key"
    export MINIMAX_BASE_URL="https://api.minimax.chat/v1"   # 按实际填写
"""

import os
import httpx
from anthropic import Anthropic
import chromadb

# ─────────────────────────────────────────────
# 1. 初始化客户端
# ─────────────────────────────────────────────
MINIMAX_API_KEY = "sk-1DzKOu6vgdlJojfW3xgJNH8gSCPmjv2mg12C7KaAY3iP0VMI"
EMBEDDING_BASE_URL = "https://ai-api.orayer.com/v1"
CHAT_BASE_URL = "https://ai-api.orayer.com"

client = Anthropic(
    api_key=MINIMAX_API_KEY,
    base_url=CHAT_BASE_URL,
)

# ─────────────────────────────────────────────
# Embedding 函数（调用 orayer Embedding API）
# ─────────────────────────────────────────────
def get_embedding(texts: list[str], model: str = "qwen/qwen3-embedding-8b") -> list[list[float]]:
    """调用 Embedding API 将文本转为向量"""
    with httpx.Client(timeout=60.0) as http:
        resp = http.post(
            f"{EMBEDDING_BASE_URL}/embeddings",
            headers={
                "Authorization": f"Bearer {MINIMAX_API_KEY}",
                "Content-Type": "application/json",
            },
            json={"input": texts, "model": model},
        )
        resp.raise_for_status()
        data = resp.json()
        return [item["embedding"] for item in data["data"]]

# 本地 Chroma 向量数据库
chroma_client = chromadb.Client()
collection = chroma_client.get_or_create_collection("knowledge_base")


# ─────────────────────────────────────────────
# 2. 建立知识库（把文档切块 → 向量化 → 存入 Chroma）
# ─────────────────────────────────────────────
def build_knowledge_base(documents: list[dict]):
    """
    documents 格式:
        [{"id": "doc1", "text": "文档内容..."}]
    """
    texts = [d["text"] for d in documents]
    ids   = [d["id"]   for d in documents]

    # 生成向量
    embeddings = get_embedding(texts)

    # 存入 Chroma
    collection.upsert(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
    )
    print(f"✅ 知识库已建立，共 {len(documents)} 条文档")


# ─────────────────────────────────────────────
# 3. 检索相关文档
# ─────────────────────────────────────────────
def retrieve(query: str, top_k: int = 3) -> list[str]:
    query_embedding = get_embedding([query])
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k,
    )
    return results["documents"][0]  # 返回最相关的 top_k 段文本


# ─────────────────────────────────────────────
# 4. RAG 问答（检索 + 生成）
# ─────────────────────────────────────────────
def rag_ask(question: str) -> str:
    # Step 1: 检索相关文档
    relevant_docs = retrieve(question)
    context = "\n\n---\n\n".join(relevant_docs)

    # Step 2: 拼接 Prompt
    prompt = f"""请根据以下参考资料回答问题。如果资料中没有相关信息，请如实说明，不要编造。

【参考资料】
{context}

【问题】
{question}
"""

    # Step 3: 调用 Minimax（Anthropic 兼容接口）
    response = client.messages.create(
        model="anthropic/claude-sonnet-4.6",  # 按 Minimax 支持的模型名填写
        max_tokens=1024,
        messages=[{"role": "user", "content": prompt}],
    )

    return response.content[0].text


# ─────────────────────────────────────────────
# 5. 示例运行
# ─────────────────────────────────────────────
if __name__ == "__main__":
    # 示例：公司内部知识库
    sample_docs = [
        {
            "id": "doc1",
            "text": "公司报销流程：员工需在费用发生后7个工作日内提交报销申请，"
                    "附上原始发票。500元以下由直属经理审批，500元以上需财务总监审批。"
                    "报销款项将在审批通过后3个工作日内打入员工工资账户。",
        },
        {
            "id": "doc2",
            "text": "年假政策：入职满1年可享受5天年假，满3年10天，满5年15天。"
                    "年假需提前3天通过OA系统申请，经理审批后方可休假。"
                    "当年未使用的年假可顺延至次年3月底，逾期作废。",
        },
        {
            "id": "doc3",
            "text": "远程办公规定：员工每周最多可申请2天居家办公，"
                    "需提前1天在企业微信群报备，并保证工作时间内在线响应。"
                    "试用期员工不享受远程办公权限。",
        },
    ]

    # 建立知识库
    build_knowledge_base(sample_docs)

    # 问答测试
    questions = [
        "报销要多少天内提交？超过500元怎么审批？",
        "我入职两年了，有几天年假？",
        "我能在家办公吗？有什么限制？",
    ]

    for q in questions:
        print(f"\n{'='*50}")
        print(f"❓ 问题：{q}")
        print(f"💬 回答：{rag_ask(q)}")
