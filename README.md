# CMU Book Summaries — Topic Modeling

**Author:** Reese (Reezy) Hudson  
**Tools:** Python, Gensim, NLTK, pandas, Matplotlib, pyLDAvis, Hugging Face Datasets

## Project overview

This project investigates how unsupervised natural language processing can identify recurring themes within a large collection of book summaries. Instead of relying on preassigned genre labels, the analysis uses Latent Dirichlet Allocation (LDA) to discover groups of words that often occur together and estimate a distribution of topics for each book. The objective is to evaluate whether these inferred themes are sufficiently interpretable to support information discovery, collection organization, and future recommendation applications.

The original analysis was completed as undergraduate Applied AI coursework. This repository preserves the original notebook and its recorded results, while adding a reproducible command-line workflow, machine-readable results, and documentation.

## Data

The [CMU Book Summaries dataset](https://huggingface.co/datasets/textminr/cmu-book-summaries) contains 16,559 records in the training split used in the original analysis. Each record includes a book title, author, publication year, and narrative summary. The source dataset is downloaded automatically when the training script runs; the original summaries are not bundled in this repository. See the source dataset card and upstream terms before redistributing or reusing its text.

| Field | Description |
|---|---|
| `title` | Book title |
| `author` | Author name, when available |
| `pub_year` | Publication year, when available |
| `summary` | Book summary used as the modeling input |

## Methodology

1. Load the training split and remove missing or blank summaries.
2. Normalize text into lowercase tokens and remove English stopwords, plus a custom list of common literary and narrative terms.
3. Build a bag-of-words dictionary, excluding terms occurring in fewer than five documents or in more than half of the corpus.
4. Fit a five-topic LDA model to the corpus using ten passes and a fixed random seed.
5. Inspect the most probable terms, assign interpretive topic labels, and examine the distribution of dominant topics.
6. Compare three-, five-, seven-, and nine-topic models on a random sample of 5,000 summaries using the c_v coherence metric.
7. Visualize topic relationships and term distributions through an interactive pyLDAvis map.

## Findings from the original notebook

The original workflow processed **16,559 book summaries**, with **31,087 distinct retained words** after vocabulary filtering. The five-topic model yielded the following manually interpreted themes:

| Topic | Interpretive label | Representative terms |
|---|---|---|
| 0 | Science fiction and aliens | ship, earth, crew, planet |
| 1 | American history | war, states, government, american |
| 2 | Romantic drama | love, father, family, king |
| 3 | Family drama | father, mother, family, school |
| 4 | Medieval drama | king, battle, army, magic |

![Dominant topics in the original five-topic model](figures/dominant_topics.png)

The coherence comparison found the highest recorded score with seven topics, although the difference from five topics was small.

| Number of topics | c_v coherence |
|---:|---:|
| 3 | 0.2901 |
| 5 | 0.3137 |
| 7 | **0.3149** |
| 9 | 0.3059 |

![Original coherence comparison](figures/coherence_comparison.png)

These scores and figures are archived outputs from the original coursework, not new benchmark results. Five topics were used for the primary exploratory model; seven was the best candidate within the separate sampled comparison. The results illustrate the trade-off between greater thematic specificity and interpretability.

### Practical applications and limitations

Topic modeling could support semantic browsing of library collections by identifying books with related themes. The document-topic probabilities could form a starting point for a content-based recommendation system, but this project does not implement or validate a deployed recommendation engine.

LDA treats summaries as bags of words and does not preserve word order or contextual meaning. Broad literary terms can remain influential even after preprocessing, and related themes may overlap. Coherence is a diagnostic measure, not predictive accuracy or proof of genre validity. The topic labels are subjective interpretations rather than ground-truth classifications. Repeated model training can change topic order and results, so new runs display representative terms instead of assuming that the original topic numbers have the same meaning.

## Run locally

Use Python 3.11 or 3.12 in a virtual environment. The first run requires internet access to obtain the dataset and NLTK stopwords.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
```

Training the full corpus and four coherence models may take considerable time. For a shorter run without the coherence comparison or interactive map:

```bash
python train.py --max-documents 1000 --passes 2 --skip-coherence --skip-visualization
```

If the dataset was downloaded separately, run with its actual local CSV or Parquet path:

```bash
python train.py --local data/book_summaries.parquet
```

Training generates CSV files, plots, a JSON run summary, and an interactive HTML topic map in `results/`. The optional `--save-model` flag saves the fitted model and dictionary. Generated results, raw data, virtual environments, and local IDE settings are excluded from version control by default.

Run validation tests:

```bash
python -m unittest discover -s tests
```

## Repository structure

| Path | Purpose |
|---|---|
| `notebooks/topic_modeling.ipynb` | Original coursework notebook and recorded outputs |
| `train.py` | Reproducible local analysis workflow |
| `story_stopwords.txt` | Custom stopwords from the original experiment |
| `figures/` | Original charts and recorded numeric results |
| `docs/model_card.md` | Model scope, evaluation, and limitations |
| `tests/` | Input validation tests |
| `requirements.txt` | Python package dependencies |
| `results/` | Locally generated outputs, excluded from Git |

## Acknowledgments

The original project was completed as part of undergraduate Applied AI coursework at the University of Tennessee, Knoxville. The course provided the lab objectives. Dataset credit belongs to the CMU Book Summaries project and the maintainers of its Hugging Face distribution.
