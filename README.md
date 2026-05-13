# RAG Demo

基于 Chroma 向量数据库 + RAG 的问答系统，使用 orayer API 提供 embedding 和 chat 服务。

## 环境准备

```bash
pip install anthropic chromadb httpx
```

## 运行

```bash
python rag_demo.py
```

## 配置

编辑 `rag_demo.py` 中的 API 配置：
- `MINIMAX_API_KEY`: orayer API Key
- `EMBEDDING_BASE_URL`: Embedding 服务地址
- `CHAT_BASE_URL`: Chat 服务地址

## 架构

```
你的问题
   │
   ▼
[orayer Embedding API]  ← 把问题转成向量
   │
   ▼
[Chroma 向量数据库]  ← 找最相关的文档片段（top 3）
   │
   ▼
[拼接 Prompt]  ← 问题 + 检索到的资料
   │
   ▼
[orayer Chat API]  ← Anthropic SDK 调用
   │
   ▼
最终回答 ✅
```

## 替换成你自己的文档

修改 `sample_docs` 列表，换成你自己的内容：

```python
sample_docs = [
    {"id": "唯一ID", "text": "文档内容..."},
    ...
]
```

## Chroma 持久化（可选）

如果希望重启后数据不丢失，把 Chroma 改为持久化模式：

```python
chroma_client = chromadb.PersistentClient(path="./chroma_db")
```