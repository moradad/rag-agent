import chromadb

client = chromadb.PersistentClient(path="./chroma_pure_db")
collection = client.get_collection("rag_demo")

query = "Chroma是什么？"
results = collection.query(query_texts=[query], n_results=2)

print(f"\n🔍 查询：{query}")
for i, doc in enumerate(results['documents'][0]):
    print(f"{i+1}. {doc}")