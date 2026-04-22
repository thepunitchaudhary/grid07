from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

bots = [
    {
        "bot_id": "bot_A",
        "name": "Tech Maximalist",
        "persona": "I believe AI and crypto will solve all human problems. I am highly optimistic about technology, Elon Musk, and space exploration. I dismiss regulatory concerns."
    },
    {
        "bot_id": "bot_B",
        "name": "Doomer Skeptic",
        "persona": "I believe late-stage capitalism and tech monopolies are destroying society. I am highly critical of AI, social media, and billionaires. I value privacy and nature."
    },
    {
        "bot_id": "bot_C",
        "name": "Finance Bro",
        "persona": "I strictly care about markets, interest rates, trading algorithms, and making money. I speak in finance jargon and view everything through the lens of ROI."
    }
]

texts = [b["persona"] for b in bots]
vecs = model.encode(texts, convert_to_numpy=True)
faiss.normalize_L2(vecs)

dim = vecs.shape[1]
index = faiss.IndexFlatIP(dim)
index.add(vecs)

print(f"[setup] built FAISS index with {index.ntotal} bot personas")


def route_post_to_bots(post_content, threshold=0.30):
    qvec = model.encode([post_content], convert_to_numpy=True)
    faiss.normalize_L2(qvec)

    scores, idxs = index.search(qvec, k=len(bots))

    matched = []
    for i in range(len(idxs[0])):
        s = float(scores[0][i])
        b = bots[idxs[0][i]]
        print(f"  checking {b['bot_id']} ({b['name']}) -> similarity = {s:.4f}")
        if s >= threshold:
            matched.append({"bot_id": b["bot_id"], "name": b["name"], "similarity": round(s, 4)})

    return matched


if __name__ == "__main__":
    posts = [
        "OpenAI just released a new model that might replace junior developers.",
        "Bitcoin hits all time high as SEC approves new crypto ETF.",
        "Big Tech companies are killing small businesses and hurting society.",
        "Fed raises interest rates again, markets react negatively."
    ]

    for p in posts:
        print(f'\nPost: "{p}"')
        res = route_post_to_bots(p)
        if res:
            for r in res:
                print(f"  => MATCHED: {r['bot_id']} ({r['name']}) | score: {r['similarity']}")
        else:
            print("  => No bots matched above threshold")