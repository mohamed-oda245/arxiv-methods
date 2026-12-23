#!/usr/bin/env python3
"""What cs.LG is actually about in the sampled window.

Reads arXiv API XML dumps from data/, counts method mentions, clusters abstracts
with TF-IDF + k-means, and writes report.html, methods.csv and figure.png.
No network calls at analysis time: the XML is committed so the numbers can be
reproduced without re-querying arXiv.
"""
import glob, json, re, html, datetime as dt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.cluster import KMeans
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

NS = "{http://www.w3.org/2005/Atom}"
import xml.etree.ElementTree as ET

FRAMING = {
    "Benchmark / evaluation": r"benchmark|evaluation suite|leaderboard",
    "Safety / alignment": r"alignment|jailbreak|safety",
    "Interpretability": r"interpretab|explainab|mechanistic",
    "Time series / forecasting": r"time series|forecast",
}

METHODS = {
    "LLM / language model": r"\bllms?\b|large language model",
    "Transformer": r"transformer",
    "Diffusion": r"diffusion",
    "Reinforcement learning": r"reinforcement learning|\brl\b|policy gradient|\bppo\b|\bdpo\b|\bgrpo\b",
    "Graph neural network": r"graph neural|\bgnns?\b|message passing",
    "Retrieval / RAG": r"retrieval[- ]augmented|\brag\b|retrieval",
    "Agents": r"\bagents?\b|agentic",
    "Multimodal / VLM": r"multimodal|vision[- ]language|\bvlms?\b",
    "Preference tuning": r"\brlhf\b|preference optimization|\bdpo\b",
    "Federated learning": r"federated",
    "Compression / quantisation": r"quantis|quantiz|pruning|distillation",
    "Theory / optimisation": r"regret|convergence|generalization bound|theoretical",
}

def load():
    papers, seen = [], set()
    for f in sorted(glob.glob("data/raw*.xml")):
        for e in ET.parse(f).getroot().findall(NS + "entry"):
            pid = (e.findtext(NS + "id") or "").strip()
            if not pid or pid in seen:
                continue
            seen.add(pid)
            title = " ".join((e.findtext(NS + "title") or "").split())
            summ = " ".join((e.findtext(NS + "summary") or "").split())
            pub = (e.findtext(NS + "published") or "").strip()
            cat = e.find("{http://arxiv.org/schemas/atom}primary_category")
            papers.append({
                "id": pid.rsplit("/", 1)[-1],
                "title": title,
                "abstract": summ,
                "published": pub,
                "day": pub[:10],
                "category": cat.get("term") if cat is not None else "",
                "authors": len(e.findall(NS + "author")),
            })
    papers.sort(key=lambda p: p["published"])
    return papers

def main():
    papers = load()
    if not papers:
        raise SystemExit("no papers in data/")
    days = sorted({p["day"] for p in papers})
    window = f"{days[0]} to {days[-1]}"

    # method mentions
    def count(d):
        out = []
        for name, pat in d.items():
            rx = re.compile(pat, re.I)
            n = sum(1 for p in papers if rx.search(p["title"] + " " + p["abstract"]))
            out.append((name, n, 100.0 * n / len(papers)))
        out.sort(key=lambda r: -r[1])
        return out
    rows = count(METHODS)
    frows = count(FRAMING)

    # clusters
    texts = [p["title"] + ". " + p["abstract"] for p in papers]
    stop = list(ENGLISH_STOP_WORDS) + ["we", "our", "this", "these", "paper", "propose", "proposed",
            "results", "show", "using", "based", "method", "methods", "approach", "however", "also",
            "model", "models", "training", "data", "learning", "network", "networks", "neural",
            "test", "performance", "task", "tasks", "state", "art", "new", "novel", "existing",
            "demonstrate", "empirical", "experiments", "achieves", "achieve", "improve", "improves"]
    vec = TfidfVectorizer(max_features=20000, min_df=3, stop_words=stop,
                          sublinear_tf=True, ngram_range=(1, 2))
    X = vec.fit_transform(texts)
    k = 8
    km = KMeans(n_clusters=k, n_init=10, random_state=7).fit(X)
    terms = np.array(vec.get_feature_names_out())
    clusters = []
    for c in range(k):
        idx = np.where(km.labels_ == c)[0]
        centroid = X[idx].mean(axis=0).A1
        top = terms[np.argsort(-centroid)[:6]]
        clusters.append({
            "size": int(len(idx)),
            "share": round(100.0 * len(idx) / len(papers), 1),
            "terms": [t for t in top],
            "examples": [papers[i]["title"] for i in idx[:3]],
        })
    clusters.sort(key=lambda c: -c["size"])
    for i, c in enumerate(clusters):
        c["label"] = ", ".join(c["terms"][:3])
        c["id"] = i

    # figure: method shares + volume per day
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1.35, 1]})
    names = [r[0] for r in rows][::-1]
    vals = [r[2] for r in rows][::-1]
    ax1.barh(names, vals, color="#2b3238", height=.62)
    for y, v in enumerate(vals):
        ax1.text(v + .6, y, f"{v:.1f}%", va="center", fontsize=8, color="#2b3238")
    ax1.set_xlabel("% of sampled papers mentioning the method")
    ax1.set_title(f"Method mentions, cs.LG, {len(papers):,} papers, {window}", fontsize=10, loc="left")
    ax1.set_xlim(0, max(vals) * 1.22)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.tick_params(labelsize=8)

    per_day = [(d, sum(1 for p in papers if p["day"] == d)) for d in days]
    ax2.bar([d[5:] for d, _ in per_day], [n for _, n in per_day], color="#8b8477", width=.62)
    ax2.set_title("Submissions per day in the sample", fontsize=10, loc="left")
    ax2.set_ylabel("papers")
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig("figure.png", dpi=160)
    plt.close(fig)

    with open("methods.csv", "w") as f:
        f.write("method,papers,share_pct\n")
        for n, c, s in rows:
            f.write(f'"{n}",{c},{s:.1f}\n')

    with open("papers.csv", "w") as f:
        f.write("id,published,cluster,title\n")
        for i, p in enumerate(papers):
            f.write(f'{p["id"]},{p["published"]},{clusters and km.labels_[i]},"{p["title"].replace(chr(34), chr(39))}"\n')

    top = rows[0]
    # report
    def esc(s): return html.escape(s)
    def table(rr):
        return "\n".join(
            f"<tr><td>{esc(n)}</td><td class=n>{c:,}</td><td class=n>{s:.1f}%</td></tr>"
            for n, c, s in rr)
    rows_html = table(rows)
    frows_html = table(frows)
    cl_html = "\n".join(
        f"<tr><td class=n>{c['size']:,}<span class=sub>{c['share']}%</span></td>"
        f"<td><b>{esc(', '.join(c['terms'][:4]))}</b>"
        f"<div class=sub>{esc(c['examples'][0])}</div></td></tr>" for c in clusters)
    day_html = " ".join(f"<span class=pill>{d[5:]} · {n}</span>" for d, n in per_day)
    doc = f"""<!doctype html><html lang=en><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>cs.LG method census — {window}</title>
<style>
:root{{--ink:#14181c;--ink2:#4a5259;--ink3:#6b7278;--paper:#f7f5f0;--line:#d8d3c7}}
*{{box-sizing:border-box}}
body{{margin:0;background:var(--paper);color:var(--ink);
 font:16px/1.6 -apple-system,BlinkMacSystemFont,"Segoe UI",Helvetica,Arial,sans-serif}}
main{{max-width:980px;margin:0 auto;padding:40px 22px 70px}}
h1{{font-size:30px;line-height:1.2;margin:0 0 6px;letter-spacing:-.01em}}
.sub{{color:var(--ink3);font-size:13px}}
h2{{font-size:15px;text-transform:uppercase;letter-spacing:.08em;margin:38px 0 10px;
 color:var(--ink2);border-bottom:1px solid var(--line);padding-bottom:6px}}
.kpis{{display:flex;flex-wrap:wrap;gap:26px;margin:22px 0 4px}}
.kpi b{{display:block;font-size:26px;font-variant-numeric:tabular-nums}}
.kpi span{{font-size:12px;color:var(--ink3);text-transform:uppercase;letter-spacing:.06em}}
table{{width:100%;border-collapse:collapse;font-size:14px}}
th,td{{text-align:left;padding:7px 10px 7px 0;border-bottom:1px solid var(--line);vertical-align:top}}
th{{font-size:11px;text-transform:uppercase;letter-spacing:.07em;color:var(--ink3);font-weight:600}}
td.n{{font-variant-numeric:tabular-nums;white-space:nowrap;width:110px}}
td.n span{{display:block;font-size:11px;color:var(--ink3)}}
img{{width:100%;height:auto;border:1px solid var(--line);background:#fff}}
.pill{{display:inline-block;font-size:12px;border:1px solid var(--line);padding:2px 8px;margin:0 6px 6px 0;
 font-variant-numeric:tabular-nums;color:var(--ink2)}}
.lead{{font-size:17px;max-width:64ch}}
.note{{border-left:2px solid var(--ink);padding:2px 0 2px 14px;color:var(--ink2);font-size:14px;margin:18px 0}}
footer{{margin-top:46px;border-top:1px solid var(--line);padding-top:14px;font-size:12px;color:var(--ink3)}}
</style>
<main>
<h1>What cs.LG is actually about</h1>
<p class=sub>arXiv category cs.LG, {len(papers):,} submissions published {window}. Sampled from the
arXiv API, five pages of 500, sorted by submission date.</p>

<p class=lead>The single most mentioned method family is <b>{esc(top[0])}</b>, in
<b>{top[2]:.1f}%</b> of abstracts, ahead of {esc(rows[1][0])} at {rows[1][2]:.1f}% and
{esc(rows[2][0])} at {rows[2][2]:.1f}%. Over a ten-day window that is the field's centre of mass,
not a prediction about what works.</p>

<div class=kpis>
<div class=kpi><b>{len(papers):,}</b><span>papers</span></div>
<div class=kpi><b>{len(days)}</b><span>days covered</span></div>
<div class=kpi><b>{sum(p['authors'] for p in papers)/len(papers):.1f}</b><span>authors per paper</span></div>
<div class=kpi><b>{len(clusters)}</b><span>clusters</span></div>
</div>

<h2>Method families</h2>
<p class=sub>A paper counts once per family, by regular expression over title and abstract, so the
column does not sum to 100%.</p>
<table><thead><tr><th>Method family</th><th>Papers</th><th>Share</th></tr></thead>
<tbody>{rows_html}</tbody></table>

<h2>Framing: what the papers are for</h2>
<p class=sub>The same counting rule, for the categories that say what a paper does rather than how it
does it.</p>
<table><thead><tr><th>Framing</th><th>Papers</th><th>Share</th></tr></thead>
<tbody>{frows_html}</tbody></table>

<h2>Volume</h2>
<p>{day_html}</p>
<p class=sub>The last day is partial: the API returns the newest 2,000 papers in this category, so
{window.split(" to ")[1]} stops part-way through the day. Daily bars are counts in the sample, not the
day's full submission volume.</p>

<h2>What the abstracts group into</h2>
<p class=sub>TF-IDF over title and abstract, k-means with k=8, labels are the four highest-weight
terms in each centroid. The examples are the first three titles in the cluster, not a curated pick.</p>
<table><thead><tr><th>Cluster</th><th>Label and example</th></tr></thead><tbody>{cl_html}</tbody></table>

<h2>Figure</h2>
<img src="figure.png" alt="Method mention shares and submissions per day">

<div class=note><b>What this does not do.</b> It counts words in abstracts, not methods in code, so a
paper that uses a transformer without naming it is invisible here, and one that names it in passing
counts the same as one built on it. Clusters are unstable at k=8 and depend on the stop list. The
window is ten days in December 2026 and says nothing about the rest of the year. The raw XML is
committed, so every number can be recomputed: <code>python3 analyze.py</code>.</div>

<footer>Data: arXiv API, cs.LG, {window}. arXiv metadata is redistributed under the arXiv API terms,
which allow metadata reuse with attribution to arXiv and the authors. Abstract text remains the
authors' own. Code: MIT.</footer>
</main></html>"""
    open("report.html", "w").write(doc)
    json.dump({"window": window, "papers": len(papers), "methods": rows, "framing": frows,
               "clusters": [{k2: v for k2, v in c.items()} for c in clusters]},
              open("summary.json", "w"), indent=1)
    print(f"papers {len(papers)}  window {window}")
    print("top methods:", [(r[0], r[2]) for r in rows[:5]])
    print("clusters:", [(c['size'], c['label']) for c in clusters])

if __name__ == "__main__":
    main()
