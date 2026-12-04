# -*- coding: utf-8 -*-
"""
最简 RAG 问答程序(智谱 GLM + 智谱 embedding-3 + Chroma 本地向量库)
整体流程:
  读取 Markdown -> 切块 -> 向量化入库 -> 用户提问 -> 检索最相关片段 -> 交给 GLM 回答
"""
import sys
from pathlib import Path
import os

import chromadb
from openai import OpenAI
from dotenv import load_dotenv

sys.stdout.reconfigure(encoding="utf-8")  # 让 Windows 控制台正常显示中文

# ==================== 配置区(按需修改) ====================
load_dotenv()                          # 读 .env 文件，把里面的键值塞进 os.environ
API_KEY = os.environ.get("ZHIPU_API_KEY") 
BASE_URL = "https://open.bigmodel.cn/api/paas/v4"  # 智谱 API 地址
LLM_MODEL = "glm-4-flash"      # 对话模型(可换成 glm-4.6 等)
EMBED_MODEL = "embedding-3"    # 智谱向量化模型

DOC_PATH = Path(__file__).resolve().parent / "第一章 初识智能体.md"
PERSIST_DIR = Path(__file__).resolve().parent / "chroma_db"  # 本地向量库存放位置

CHUNK_SIZE = 500    # 每个片段最大字符数
CHUNK_OVERLAP = 80  # 相邻片段重叠字符数(避免句子被切断丢失上下文)
TOP_K = 3           # 每次检索取最相关的几个片段
# =========================================================

client = None


def split_text(text: str) -> list[str]:
    """把长文档切成小块:优先按空行分段,太长的段落再硬切。"""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks: list[str] = []
    buf = ""
    for para in paragraphs:
        if len(para) > CHUNK_SIZE:
            # 超长段落:按固定步长硬切
            step = CHUNK_SIZE - CHUNK_OVERLAP
            for i in range(0, len(para), step):
                piece = para[i:i + CHUNK_SIZE]
                if len(piece) > 50:
                    chunks.append(piece)
            continue
        if len(buf) + len(para) <= CHUNK_SIZE:
            buf = (buf + "\n\n" + para).strip()
        else:
            if len(buf) > 50:
                chunks.append(buf)
            tail = buf[-CHUNK_OVERLAP:] if buf else ""  # 带上一段的结尾,保留上下文
            buf = (tail + "\n\n" + para).strip()
    if len(buf) > 50:
        chunks.append(buf)
    return chunks


def embed_texts(texts: list[str]) -> list[list[float]]:
    """调用智谱 embedding-3,把文本批量变成向量。"""
    embeddings: list[list[float]] = []
    batch = 16
    for i in range(0, len(texts), batch):
        part = texts[i:i + batch]
        resp = client.embeddings.create(model=EMBED_MODEL, input=part)
        embeddings.extend(item.embedding for item in resp.data)
        print(f"  已向量化 {min(i + batch, len(texts))}/{len(texts)} 块")
    return embeddings


def build_index(chunks: list[str]):
    """把片段+向量写入本地 Chroma 库;已有同规模索引时直接复用。"""
    db = chromadb.PersistentClient(path=str(PERSIST_DIR))
    col = db.get_or_create_collection("chapter1")
    if col.count() == len(chunks):
        print("检测到已有索引,直接复用(不用重新付费向量化)")
        return col
    if col.count() > 0:
        col.delete(ids=col.get()["ids"])
    embeddings = embed_texts(chunks)
    ids = [f"chunk-{i}" for i in range(len(chunks))]
    col.upsert(ids=ids, documents=chunks, embeddings=embeddings)
    print(f"索引完成:共 {col.count()} 个片段,保存在 {PERSIST_DIR}")
    return col


SYSTEM_PROMPT = (
    "你是一个严谨的中文问答助手。请只根据用户提供的参考片段回答问题,"
    "如果参考片段中没有足够信息,就明确说「根据现有资料无法回答」。"
)


def ask(question: str, col):
    """一次完整的 RAG 问答:检索 -> 拼接上下文 -> 生成回答。"""
    # 1. 把问题也变成向量
    q_emb = client.embeddings.create(
        model=EMBED_MODEL, input=[question]
    ).data[0].embedding
    # 2. 在向量库里找最相关的 TOP_K 个片段
    result = col.query(query_embeddings=[q_emb], n_results=TOP_K)
    docs = result["documents"][0]
    # 3. 把片段塞进提示词,交给 GLM
    context = "\n\n".join(f"【片段{i+1}】{d}" for i, d in enumerate(docs))
    resp = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"参考片段:\n{context}\n\n问题:{question}"},
        ],
        temperature=0.2,
    )
    return resp.choices[0].message.content, docs


def main():
    global client
    if not API_KEY:
        print("没读到 ZHIPU_API_KEY：请检查 .env 文件是否存在，或系统环境变量是否设置")
        return
    if not DOC_PATH.exists():
        print(f"找不到文档: {DOC_PATH}")
        return

    client = OpenAI(api_key=API_KEY, base_url=BASE_URL)   # 检查通过后才创建

    print(f"正在读取文档: {DOC_PATH.name}")
    text = DOC_PATH.read_text(encoding="utf-8")
    chunks = split_text(text)
    print(f"文档共 {len(text)} 字符,切成 {len(chunks)} 个片段")
    col = build_index(chunks)

    print("\n可以开始提问了(输入 q 退出)")
    while True:
        question = input("\n你的问题> ").strip()
        if not question:
            continue
        if question.lower() == "q":
            break
        try:
            answer, docs = ask(question, col)
        except Exception as e:
            print(f"出错: {e}")
            continue
        print("\n===== 检索到的片段(用于检验检索效果) =====")
        for i, d in enumerate(docs):
            preview = d[:120].replace("\n", " ")
            print(f"[片段{i+1}] {preview}...")
        print("\n===== 回答 =====")
        print(answer)


if __name__ == "__main__":
    main()
