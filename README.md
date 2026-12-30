# Fake news and misinformation detection: ML survey project

Team 3 survey project for the course *Machine Learning Survey Project* (domain: fake news and misinformation detection).
Team: Ishtiak Rahman and Omor Sultan.

## What is in this repository

- `papers/`: the annotated paper list (29 papers), with the taxonomy, comparison, datasets, research gaps and reproduction results.
- `taxonomy/`: the taxonomy diagram, as PNG and SVG.
- `slides/`: the presentation slides, with speaker notes.
- `reproduction/`: our reproductions of published papers, each in its own folder with a notebook, logs, results and a `NOTES.md`.

## Reproductions

| Paper | Status | Notes |
|---|---|---|
| SheepDog (Wu, Guo, Hooi, KDD 2024): robust fake news detection against LLM-empowered style attacks | Done: PolitiFact, 10 runs; accuracy 87.6% (original) and 80.0% (adversarial A) vs the paper's 88.4% and 81.1% | [`reproduction/sheepdog/NOTES.md`](reproduction/sheepdog/NOTES.md) |
| Prompt-and-Align (Wu et al., CIKM 2023): few-shot fake news detection with prompting and a news graph | Done: PolitiFact, 20 runs per setting; accuracy 79.8 / 82.3 / 87.3 / 89.1% with 16 / 32 / 64 / 128 training articles vs the paper's 85.3 / 83.7 / 86.8 / 89.5% | [`reproduction/prompt and align/NOTES.md`](reproduction/prompt%20and%20align/NOTES.md) |

## How the reproductions are run

Each reproduction is a Google Colab notebook that clones the authors' code, records the environment, applies any compatibility fixes, runs the experiment and compares the results with the paper. Model checkpoints and large data files are not committed.
