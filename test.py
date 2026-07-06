# from sentence_transformers import SentenceTransformer

# emb_model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

# embeddings = emb_model.encode("i am fine")
# print(embeddings)
# print("\n",type(embeddings))
# p=embeddings.astype(float).tolist()
# print(f"p is:{p}\ntype of p is:{type(p)}")
# # print("\n",embeddings.astype(float).tolist())
from dataclasses import dataclass

@dataclass
class a():
    t:int
    h:str
    
def o() -> a:
    return a(
        t=3,
        h="dsg"
    )
    
p=o()
print(p["t"])