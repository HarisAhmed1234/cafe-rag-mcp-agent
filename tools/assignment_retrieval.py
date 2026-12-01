"""Compare the starter whole-file index with the section index on five questions."""
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from server.config import CONFIG

QUESTIONS = [
    ("When does the cafe close on Friday?", "hours_access.txt"),
    ("Can my dog sit outdoors?", "faq.txt"),
    ("What plant-based food is there?", "allergens.txt"),
    ("What does a croissant cost?", "menu_food.txt"),
    ("Is the cafe accessible by wheelchair?", "hours_access.txt"),
]

def main():
    db = chromadb.PersistentClient(path=str(CONFIG['chroma_path']))
    embed = SentenceTransformerEmbeddingFunction(model_name=CONFIG['embedding_model'])
    for question, expected in QUESTIONS:
        print('\nQUESTION:', question, '| expected source:', expected)
        for name in ('documents', 'sections'):
            c = db.get_collection(name, embedding_function=embed)
            r = c.query(query_texts=['query: ' + question], n_results=3)
            print(' ', name, '| source hit in top 3:', expected in [m['source'] for m in r['metadatas'][0]])
            for doc, meta, distance in zip(r['documents'][0], r['metadatas'][0], r['distances'][0]):
                print(f"   {meta['source']} distance={distance:.4f} chars={len(doc)}")
                print('   ', doc.removeprefix('passage: ').replace('\n', ' '))

if __name__ == '__main__':
    main()
