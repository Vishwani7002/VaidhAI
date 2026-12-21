import json
import time
import resource
import platform
from pathlib import Path
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

import retrieval as r


REPETITIONS = 3


# Optimized BM25: precompute word frequencies once.
class CachedBM25(r.BM25):

    def __init__(self, documents, k1=1.5, b=0.75):
        super().__init__(documents, k1, b)
        self.term_frequencies = [
            Counter(tokens) for tokens in self.tokenized
        ]

    def score(self, query):
        query_tokens = r.tokenize(query)
        scores = []

        for frequencies, doc_length in zip(
            self.term_frequencies, self.doc_lengths
        ):
            score = 0.0

            for word in query_tokens:
                frequency = frequencies[word]

                if frequency == 0:
                    continue

                df = self.doc_frequency[word]

                idf = np.log(
                    1 + (
                        self.total_docs - df + 0.5
                    ) / (df + 0.5)
                )

                denominator = frequency + self.k1 * (
                    1 - self.b
                    + self.b * doc_length / self.avg_length
                )

                score += idf * (
                    frequency * (self.k1 + 1)
                ) / denominator

            scores.append(score)

        return np.array(scores)


def current_rss_mb():
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024
    except Exception:
        pass
    return None


def hardware_information():
    cpu = "Unknown"
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    cpu = line.split(":", 1)[1].strip()
                    break
    except Exception:
        pass

    ram = "Unknown"
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemTotal:"):
                    ram = round(int(line.split()[1]) / 1024, 1)
                    break
    except Exception:
        pass

    return {
        "processor": cpu,
        "system_ram_mb": ram,
        "platform": platform.platform(),
        "python": platform.python_version()
    }


def search_all(
    bm25_index,
    queries,
    documents,
    vectorizer,
    svd,
    dense_matrix,
    petition_text
):
    results = []
    query_times = []

    for query in queries:
        start = time.perf_counter()

        eligible = r.apply_filters(documents, query)

        eligible_ids = {
            doc["document_id"] for doc in eligible
        }

        indices = [
            i for i, doc in enumerate(documents)
            if doc["document_id"] in eligible_ids
        ]

        search_text = query["question"]

        if query.get("input_document_id") == "matter-a-petition":
            search_text += "\n" + petition_text

        bm25_scores = bm25_index.score(search_text)

        bm25_results = r.ranking(
            bm25_scores[indices], eligible
        )

        query_tfidf = vectorizer.transform([search_text])
        query_dense = normalize(svd.transform(query_tfidf))

        dense_scores = (
            dense_matrix[indices] @ query_dense.T
        ).ravel()

        dense_results = r.ranking(
            dense_scores, eligible
        )

        hybrid_results = r.reciprocal_rank_fusion(
            bm25_results, dense_results
        )

        title_map = {
            doc["document_id"]: doc.get("title", "")
            for doc in eligible
        }

        for item in hybrid_results:
            item["title"] = title_map.get(
                item["document_id"], ""
            )

        results.append({
            "query_id": query["query_id"],
            "question": query["question"],
            "eligible_documents": len(eligible),
            "bm25": bm25_results[:5],
            "dense": dense_results[:5],
            "hybrid": hybrid_results[:5]
        })

        query_times.append(
            (time.perf_counter() - start) * 1000
        )

    return results, query_times


def main():
    print("=" * 60)
    print("TASK 5 - RETRIEVAL PERFORMANCE BENCHMARK")
    print("=" * 60)

    documents = r.load_jsonl(r.CORPUS_FILE)
    queries = r.load_jsonl(r.QUERY_FILE)
    references = r.load_jsonl(r.REFERENCE_FILE)

    corpus_texts = [doc["text"] for doc in documents]

    print("Documents:", len(documents))
    print("Queries:", len(queries))
    print("Repetitions:", REPETITIONS)

    hardware = hardware_information()

    print("\nHardware:")
    print(json.dumps(hardware, indent=2))

    # Build dense representation once for both configurations.
    print("\nBuilding shared TF-IDF and SVD representation...")

    start = time.perf_counter()

    vectorizer = TfidfVectorizer(
        max_features=50000,
        min_df=2,
        max_df=0.95,
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words="english"
    )

    tfidf_matrix = vectorizer.fit_transform(corpus_texts)

    components = min(
        100,
        len(documents) - 1,
        tfidf_matrix.shape[1] - 1
    )

    svd = TruncatedSVD(
        n_components=components,
        n_iter=7,
        random_state=42
    )

    dense_matrix = normalize(
        svd.fit_transform(tfidf_matrix)
    )

    dense_build_seconds = time.perf_counter() - start

    print("Dense index build time:", round(dense_build_seconds, 3), "seconds")
    print("TF-IDF features:", tfidf_matrix.shape[1])
    print("SVD dimensions:", components)

    petition_text = r.load_petition_text()

    configurations = {
        "baseline": r.BM25,
        "optimized": CachedBM25
    }

    benchmark = {}

    for name, bm25_class in configurations.items():
        print("\nTesting:", name)

        start = time.perf_counter()
        index = bm25_class(corpus_texts)
        index_build_seconds = time.perf_counter() - start

        print("BM25 index build:", round(index_build_seconds, 3), "seconds")

        all_times = []
        final_results = None

        for repetition in range(REPETITIONS):
            results, times = search_all(
                index,
                queries,
                documents,
                vectorizer,
                svd,
                dense_matrix,
                petition_text
            )

            all_times.extend(times)
            final_results = results

        metrics = r.evaluate(final_results, references)

        benchmark[name] = {
            "index_build_seconds": index_build_seconds,
            "average_query_ms": float(np.mean(all_times)),
            "median_query_ms": float(np.median(all_times)),
            "total_query_seconds": float(sum(all_times) / 1000),
            "recall_at_5": metrics["hybrid"]["Recall@5"],
            "mrr_at_5": metrics["hybrid"]["MRR@5"],
            "results": final_results
        }

        print("Average query time (ms):",
              round(benchmark[name]["average_query_ms"], 3))
        print("Recall@5:", metrics["hybrid"]["Recall@5"])
        print("MRR@5:", metrics["hybrid"]["MRR@5"])

        del index

    # Verify that optimization did not change search results.
    baseline_results = benchmark["baseline"]["results"]
    optimized_results = benchmark["optimized"]["results"]

    identical = True

    for old, new in zip(baseline_results, optimized_results):
        if old["query_id"] != new["query_id"]:
            identical = False
            break

        for method in ["bm25", "dense", "hybrid"]:
            old_ids = [
                x["document_id"] for x in old[method]
            ]
            new_ids = [
                x["document_id"] for x in new[method]
            ]

            if old_ids != new_ids:
                identical = False
                break

    baseline_time = benchmark["baseline"]["average_query_ms"]
    optimized_time = benchmark["optimized"]["average_query_ms"]

    speedup = (
        baseline_time / optimized_time
        if optimized_time > 0 else None
    )

    report = {
        "hardware": hardware,
        "corpus_documents": len(documents),
        "evaluation_queries": len(queries),
        "repetitions": REPETITIONS,
        "query_cache_used": False,
        "dense_index_build_seconds": dense_build_seconds,
        "dense_features": int(tfidf_matrix.shape[1]),
        "svd_dimensions": int(components),
        "baseline": {
            k: v for k, v in benchmark["baseline"].items()
            if k != "results"
        },
        "optimized": {
            k: v for k, v in benchmark["optimized"].items()
            if k != "results"
        },
        "rankings_identical": identical,
        "query_latency_speedup": speedup,
        "current_rss_mb": current_rss_mb(),
        "peak_process_ram_mb": (
            resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        )
    }

    output_json = Path("reports/performance_results.json")
    output_txt = Path("reports/performance_report.txt")

    output_json.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8"
    )

    lines = [
        "TASK 5 - PERFORMANCE BENCHMARK",
        "=" * 45,
        "",
        f"Corpus documents: {len(documents)}",
        f"Evaluation queries: {len(queries)}",
        f"Repetitions: {REPETITIONS}",
        "Query-result cache used: No",
        "",
        "Hardware:",
        json.dumps(hardware, indent=2),
        "",
        f"Dense index build time: {dense_build_seconds:.3f} seconds",
        f"TF-IDF features: {tfidf_matrix.shape[1]}",
        f"SVD dimensions: {components}",
        ""
    ]

    for name in ["baseline", "optimized"]:
        values = benchmark[name]

        lines.extend([
            name.upper(),
            f"BM25 index build: {values['index_build_seconds']:.3f} seconds",
            f"Average query time: {values['average_query_ms']:.3f} ms",
            f"Median query time: {values['median_query_ms']:.3f} ms",
            f"Recall@5: {values['recall_at_5']:.4f}",
            f"MRR@5: {values['mrr_at_5']:.4f}",
            ""
        ])

    lines.extend([
        "OPTIMIZATION CHECK",
        f"Rankings identical: {identical}",
        f"Query latency speedup: {speedup:.3f}x" if speedup else
        "Query latency speedup: unavailable",
        f"Current RSS: {report['current_rss_mb']} MB",
        f"Peak process RAM: {report['peak_process_ram_mb']:.2f} MB",
        "",
        "Optimization: precomputed BM25 document term frequencies.",
        "The optimization trades additional index memory for reduced",
        "repeated frequency-counting work during query execution.",
        "",
        "Limitations:",
        "- Results describe this machine and this corpus size.",
        "- Only three repetitions were used.",
        "- Peak RAM is process-wide, not a per-component measurement.",
        "- The benchmark does not establish performance at larger scale."
    ])

    output_txt.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8"
    )

    print("\n" + "\n".join(lines))
    print("\nSaved:", output_json)
    print("Saved:", output_txt)


if __name__ == "__main__":
    main()
