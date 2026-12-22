# Model card: book-summary topic modeling

**Author:** Reese (Reezy) Hudson

- **Model:** Gensim LDA, a probabilistic unsupervised topic model.
- **Input:** Book-summary text from CMU Book Summaries.
- **Preprocessing:** Basic tokenization, English and custom storytelling stopwords, and vocabulary-frequency filtering.
- **Primary configuration:** Five topics, ten passes, seed 42, and two training workers.
- **Output:** Topic-word probabilities and document-topic probabilities. Documents containing no retained vocabulary receive no assigned topic in the command-line workflow.
- **Evaluation:** Original sampled c_v coherence comparison: k=3 (0.2901), k=5 (0.3137), k=7 (0.3149), and k=9 (0.3059).
- **Intended use:** Exploratory text analysis, theme discovery, and proof-of-concept library information retrieval.
- **Out of scope:** Verified genre classification, individual reader profiling, and production recommendation systems.
- **Limitations:** Results depend on preprocessing, corpus coverage, stochastic training, and human interpretation. No supervised ground truth or external test set was used. The dataset may reflect biases of the included book collection and summary authors.
- **Provenance:** Reported scores originate from the saved coursework notebook. The standalone workflow reproduces the overall method but can produce different topic IDs and scores.
