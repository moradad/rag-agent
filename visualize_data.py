import chromadb
import json

# 1. 连接到你已经存在的数据目录
client = chromadb.PersistentClient(path="./chroma_pure_db")

# 2. 获取集合（就是你的那个 rag_demo）
collection = client.get_collection("rag_demo")

# 3. 取出所有数据（不用查询，全拿回来）
all_data = collection.get()

print(f"📚 数据库中总共有 {len(all_data['ids'])} 个文本块\n")
print("=" * 60)

for i, (doc_id, doc_text) in enumerate(zip(all_data['ids'], all_data['documents'])):
    print(f"块 ID: {doc_id}")
    print(f"文本内容: {doc_text[:100]}...")  # 只显示前100字预览
    print(f"文本长度: {len(doc_text)} 字符")
    print("-" * 60)