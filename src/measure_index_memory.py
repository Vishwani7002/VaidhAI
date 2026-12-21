import sys
import time
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent))

import retrieval as r


class CachedBM25(r.BM25):
    def __init__(self, documents, k1=1.5, b=0.75):
        super().__init__(documents, k1, b)
        self.term_frequencies = [
            Counter(tokens) for tokens in self.tokenized
        ]


if len(sys.argv) != 2 or sys.argv[1] not in ("baseline", "optimized"):
    raise SystemExit("Usage: python src/measure_index_memory.py baseline|optimized")

documents = r.load_jsonl(r.CORPUS_FILE)
texts = [doc["text"] for doc in documents]

index_class = r.BM25 if sys.argv[1] == "baseline" else CachedBM25

start = time.perf_counter()
index = index_class(texts)
elapsed = time.perf_counter() - start

print("Configuration:", sys.argv[1])
print("Documents:", len(texts))
print("Index build seconds:", round(elapsed, 4))
print("Index created successfully.")
