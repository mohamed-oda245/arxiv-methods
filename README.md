# arxiv-methods

[![reproduces](https://github.com/mohamed-oda245/arxiv-methods/actions/workflows/reproduce.yml/badge.svg)](https://github.com/mohamed-oda245/arxiv-methods/actions/workflows/reproduce.yml)

What the cs.LG category is actually about, measured rather than asserted.

The script pulls the newest 2,000 submissions in arXiv category `cs.LG` from the
arXiv API, counts how many abstracts name each method family, clusters the
abstracts with TF-IDF and k-means, and writes a one-page report.

**Report:** open `report.html`. **Figure:** `figure.png`. **Numbers:** `methods.csv`,
`papers.csv`, `summary.json`.

## The sample

- 2,000 papers, category `cs.LG`, published **2026-12-13 to 2026-12-22**.
- Five API pages of 500, sorted by submission date descending, fetched 23 December 2026.
- The last day is partial: the API returns the newest 2,000 papers, so 22 December stops
  part-way through. Daily bars are counts in the sample, not full daily volume.
- Raw XML is committed in `data/`, and `analyze.py` reads it, so nothing has to be re-fetched: `python analyze.py` regenerates `methods.csv`, `papers.csv` and `summary.json` byte for byte. Checked on 23 December 2026: a fresh clone plus `pip install scikit-learn matplotlib` reproduced all three with no diff. `.github/workflows/reproduce.yml` re-runs it on every push and fails if any of the three drifts. The figure and the HTML report are written again too, but their bytes depend on the matplotlib version, so the workflow does not compare them.

## What it found

Method families, share of the 2,000 abstracts that mention each:

| Family | Papers | Share |
| --- | ---: | ---: |
| LLM / language model | 312 | 15.6% |
| Agents | 241 | 12.1% |
| Reinforcement learning | 226 | 11.3% |
| Theory / optimisation | 220 | 11.0% |
| Transformer | 175 | 8.8% |
| Compression / quantisation | 169 | 8.4% |
| Multimodal / VLM | 133 | 6.7% |
| Diffusion | 129 | 6.5% |
| Retrieval / RAG | 82 | 4.1% |
| Graph neural network | 48 | 2.4% |
| Federated learning | 34 | 1.7% |
| Preference tuning | 12 | 0.6% |

Framing, what the papers are for: benchmark or evaluation 512 (25.6%), safety and alignment
170 (8.5%), time series and forecasting 130 (6.5%), interpretability 101 (5.0%).

Clusters at k=8, labels are the four highest-weight terms in each centroid:
features/accuracy/foundation 329, finite/gaussian/error 302, error/points/trained 302,
graph/framework/structure 296, policy/agents/reinforcement 285, token/memory/attention 240,
series/time-series/forecasting 143, log/regret/bound 103.

## Reproduce

```
python3 analyze.py        # needs numpy, scikit-learn, matplotlib
```

The analysis reads only the committed XML; only `fetch.sh` touches the network. The XML is currently committed outside `data/`, so this command does not run until the files are moved there.

## What this does not do

It counts words in abstracts, not methods in code. A paper that uses a transformer without
naming it is invisible here, and one that names it in passing counts the same as one built on
it. Cluster boundaries move with k and with the stop list; k=8 is a choice, not a result. The
window is ten days in December 2026 and says nothing about the rest of the year.

## Licence

MIT, Copyright (c) 2026 Mohamed Ouda. See [LICENSE](LICENSE).

The licence covers this code. It does not cover the paper metadata or abstracts in `data/`:
those are the authors' own text, redistributed under the
[arXiv API terms](https://info.arxiv.org/help/api/tou.html), which allow metadata reuse with
attribution to arXiv and to the authors. Titles quoted in the report are attributed to their
papers by arXiv ID in `papers.csv`.

Live demo: https://mohamed-oda245.github.io/arxiv-methods/report.html — `report.html` is self-contained apart from `figure.png`.
