# Third-party software, data and licenses

BioBrain's own code is licensed under **AGPL-3.0-or-later** (see `LICENSE`); documentation and blog prose are **CC BY-SA 4.0** (see `LICENSE-CONTENT`).

## Runtime dependencies

Dependencies are installed separately and are not vendored in this repository. The main ones are permissively licensed and compatible with AGPLv3 when combined:

- **PyTorch** — BSD-3-Clause (https://github.com/pytorch/pytorch)
- **NumPy** — BSD-3-Clause (https://numpy.org)
- **Hugging Face `tokenizers`** — Apache-2.0 (https://github.com/huggingface/tokenizers)
- **Hugging Face `transformers` / `safetensors`** — Apache-2.0 (optional pretrained-cortex arms)
- **pytest** — MIT (tests only)

Check each package's own license file for exact terms and notices; no third-party source code is copied into this repository.

## Data and corpora

- **Project Gutenberg texts** used to build `corpus_v2` are public-domain works in the United States and most jurisdictions. The original Project Gutenberg headers/license/trademark terms apply to redistributed texts; do not strip or misrepresent Project Gutenberg provenance. Raw books live under `data/gutenberg_raw/` and are not needed to run the code.
- Tokenized bins (`corpus_v2/v2_*`) are derived from those public-domain texts for this project.
- Any held-out evaluation books/tasks are frozen research assets; do not add them to training data or redistribute them in a way that breaches their source terms.

## Model checkpoints and weights

Checkpoints are **not** committed to git (`runs/`, `_archive/` are local/untracked). If you redistribute a checkpoint or a bundle containing one, license it explicitly; the project's default is **AGPL-3.0-or-later** for derived model artifacts unless a file states otherwise. Always include the corresponding source or a written offer/URL to it as required by the license.

## Citations and research notes

`neuroscience_memory_review.md` and the research notes cite third-party papers via DOI/PubMed links for attribution; quoting brief excerpts is fair use/attribution, not relicensing of those works.
