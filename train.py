"""Reproduce the course LDA experiment using the public CMU Book Summaries dataset."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = "textminr/cmu-book-summaries"
TOPIC_COUNTS = (3, 5, 7, 9)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, help="Optional local CSV or Parquet file")
    parser.add_argument("--output", type=Path, default=ROOT / "results")
    parser.add_argument("--passes", type=int, default=10)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--coherence-sample", type=int, default=5000)
    parser.add_argument("--max-documents", type=int, help="Optional smaller test run")
    parser.add_argument("--skip-coherence", action="store_true")
    parser.add_argument("--skip-visualization", action="store_true")
    parser.add_argument("--save-model", action="store_true")
    args = parser.parse_args()
    for name in ("passes", "workers", "coherence_sample", "max_documents"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive")
    return args


def load_frame(local):
    import pandas as pd
    if local is None:
        from datasets import load_dataset
        return load_dataset(DATASET, split="train").to_pandas()
    if local.suffix.lower() == ".parquet":
        return pd.read_parquet(local)
    if local.suffix.lower() == ".csv":
        return pd.read_csv(local)
    raise ValueError("Local input must be a CSV or Parquet file.")


def prepare_frame(frame):
    required = {"title", "summary"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing dataset columns: {sorted(missing)}")
    frame = frame.dropna(subset=["summary"]).copy()
    return frame.loc[frame["summary"].astype(str).str.strip().ne("")].reset_index(drop=True)


def get_stopwords():
    import nltk
    from nltk.corpus import stopwords
    try:
        common = stopwords.words("english")
    except LookupError:
        if not nltk.download("stopwords", quiet=True):
            raise RuntimeError("Could not download the NLTK stopwords corpus.")
        common = stopwords.words("english")
    return set(common).union((ROOT / "story_stopwords.txt").read_text().splitlines())


def main():
    args = parse_args()

    import numpy as np
    import pandas as pd
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from gensim.utils import simple_preprocess
    from gensim.corpora import Dictionary
    from gensim.models import LdaMulticore, CoherenceModel

    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    print("Loading source dataset...", flush=True)
    df = prepare_frame(load_frame(args.local))
    if args.max_documents:
        df = df.sample(n=min(args.max_documents, len(df)), random_state=42).reset_index(drop=True)
    stopwords = get_stopwords()
    words = [[word for word in simple_preprocess(str(summary), deacc=True)
              if word not in stopwords] for summary in df["summary"]]
    dictionary = Dictionary(words)
    dictionary.filter_extremes(no_below=5, no_above=0.5)
    if not len(dictionary):
        raise ValueError("No terms remain after filtering; use more documents.")
    corpus = [dictionary.doc2bow(doc) for doc in words]
    print(f"Training five-topic LDA: {len(df):,} documents, {len(dictionary):,} terms", flush=True)

    def train(data, k):
        return LdaMulticore(corpus=data, id2word=dictionary, num_topics=k,
                            random_state=42, passes=args.passes, workers=args.workers)

    model = train(corpus, 5)
    topic_terms = []
    labels = {}
    for k in range(model.num_topics):
        terms = model.show_topic(k, topn=10)
        labels[k] = f"T{k}: " + ", ".join(term for term, _ in terms[:3])
        for rank, (term, weight) in enumerate(terms, 1):
            topic_terms.append({"topic_id": k, "rank": rank, "term": term, "weight": weight})
        print(labels[k], flush=True)
    result = df[[c for c in ("title", "author", "pub_year") if c in df.columns]].copy()
    dominant = []
    distributions = []
    for bow in corpus:
        if not bow:
            dominant.append(None)
            distributions.append([None] * model.num_topics)
            continue
        dist = dict(model.get_document_topics(bow, minimum_probability=0))
        dominant.append(max(dist, key=dist.get))
        distributions.append([dist.get(k, 0.0) for k in range(model.num_topics)])
    result["dominant_topic"] = pd.array(dominant, dtype="Int64")
    for k in range(model.num_topics):
        result[f"topic_{k}_probability"] = [row[k] for row in distributions]
    result.to_csv(out / "book_topics.csv", index=False)
    pd.DataFrame(topic_terms).to_csv(out / "topic_terms.csv", index=False)
    counts = result["dominant_topic"].value_counts().reindex(range(model.num_topics), fill_value=0)
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(range(model.num_topics), counts.values, color="#315d83")
    ax.set_xticks(range(model.num_topics), [labels[k] for k in range(model.num_topics)], rotation=20, ha="right")
    ax.set(ylabel="Number of summaries", title="Distribution of dominant LDA topics")
    fig.tight_layout()
    fig.savefig(out / "dominant_topics.png", dpi=180)
    plt.close(fig)

    scores = []
    if not args.skip_coherence:
        indices = np.random.RandomState(42).choice(len(corpus), min(args.coherence_sample, len(corpus)), replace=False)
        sample_corpus = [corpus[i] for i in indices]
        sample_words = [words[i] for i in indices]
        for k in TOPIC_COUNTS:
            print(f"Evaluating coherence for k={k}...", flush=True)
            candidate = train(sample_corpus, k)
            score = CoherenceModel(model=candidate, texts=sample_words, dictionary=dictionary,
                                   coherence="c_v", processes=1).get_coherence()
            scores.append({"topics": k, "coherence_cv": float(score)})
        pd.DataFrame(scores).to_csv(out / "coherence.csv", index=False)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.plot([s["topics"] for s in scores], [s["coherence_cv"] for s in scores],
                marker="o", color="#802b48")
        ax.set(xlabel="Number of topics", ylabel="Coherence (c_v)", title="Topic-count sensitivity")
        ax.set_xticks(TOPIC_COUNTS)
        ax.grid(alpha=.2)
        fig.tight_layout()
        fig.savefig(out / "coherence_comparison.png", dpi=180)
        plt.close(fig)

    if not args.skip_visualization:
        print("Creating interactive topic map...", flush=True)
        import pyLDAvis
        import pyLDAvis.gensim_models
        vis = pyLDAvis.gensim_models.prepare(model, corpus, dictionary, n_jobs=1, sort_topics=False, mds="mmds")
        pyLDAvis.save_html(vis, str(out / "topic_map.html"))
    if args.save_model:
        model.save(str(out / "lda.model"))
        dictionary.save(str(out / "dictionary.gensim"))
    report = {"documents": len(df), "documents_without_vocabulary": sum(not bow for bow in corpus),
              "vocabulary": len(dictionary), "topics": model.num_topics, "passes": args.passes,
              "workers": args.workers, "random_seed": 42, "coherence_results": scores,
              "best_sampled_topic_count": max(scores, key=lambda s: s["coherence_cv"])["topics"] if scores else None}
    (out / "run_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Complete. Outputs saved to {out}", flush=True)


if __name__ == "__main__":
    main()
