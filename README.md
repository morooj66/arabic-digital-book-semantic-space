# Arabic Digital Book Management using Transformer-based NLP

A semantic-similarity lab that tests whether a modern Arabic sentence-embedding model captures the fine-grained meaning distinctions that matter operationally in Arabic digital book-management workflows.

## Project Overview

Eight hand-written Arabic sentence triplets — covering edition approval, metadata updates, cover linking, audiobook review, age categorization, chapter management, digital rights, and archiving/publishing — test whether the sentence-embedding model **GATE-AraBert-v1** places a true paraphrase closer to the original sentence than two kinds of negatives: a lexically close "hard negative" that changes one key fact, and a clearly different "easy negative."

All books, IDs, and workflow states are fictional; no real publishers, authors, or copyrighted text are used.

## Objective

Test whether a modern Arabic sentence-embedding model captures fine-grained semantic distinctions that matter operationally in a book-management system — such as edition number, approval status, correct book/asset linkage, and permission level — rather than just surface-level lexical overlap.

## Technologies Used

- Python, pandas, numpy, scikit-learn
- `sentence-transformers` — `Omartificial-Intelligence-Space/GATE-AraBert-v1` (pinned revision)
- UMAP / PCA for 2D projection, Plotly for interactive visualization
- Google Colab

## Notebook Overview

- **8 original Arabic semantic triplets** (anchor, positive, hard negative, easy negative) across 8 distinct book-management workflows
- **8 distinct hard-negative mechanisms**: changed_number, changed_time, changed_entity, completed_pending, changed_condition, negation, permission_prohibition, reversed_relationship
- Automated validation: sentence uniqueness, Arabic-text and length checks, valid mechanism/difficulty/naturalness values
- 32 sentences embedded into 768-dimensional vectors; cosine similarity scores each triplet, plus an interactive 2D semantic map and a nearest-neighbor search

## Results

- **Basic success** (positive closer to anchor than both negatives): **7 / 8 triplets (87.5%)**
- **Full-order success** (positive > hard negative > easy negative): **7 / 8 triplets (87.5%)**
- The one miss: a *reversed_relationship* pair (archiving vs. restoring the same book version) — the model scored the antonym-swapped hard negative as *more* similar to the anchor (0.972) than the true paraphrase (0.903). This is a known weakness of embedding models on negation/antonym-style contrasts that share almost all other words with the original sentence, not a flaw in the example itself.
- Every other mechanism (numeric, temporal, entity, condition, completion-status, and permission changes) was correctly separated, several by a wide margin (up to +0.37 cosine similarity in favor of the true paraphrase).

## How to Run

1. Open the notebook in Google Colab (a GPU runtime downloads the model faster, but CPU works too).
2. Run the cells in order — the model ID and revision are pinned for reproducibility.
3. Change `SELECTED_TRIPLET` (1–8) to inspect any individual similarity matrix.

## Future Improvements

- Add more triplets that specifically target negation/antonym contrasts, since this was the model's one weak point.
- Compare GATE-AraBert against other Arabic/multilingual embedding models on the same triplets.
- Extend the 2D semantic map with clustering metrics rather than visual inspection alone.

## License

Released under the [MIT License](LICENSE).
