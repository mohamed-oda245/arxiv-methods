#!/bin/sh
# Re-fetch the sample. arXiv asks for ~3 s between requests; five pages takes ~15 s.
set -e
mkdir -p data
i=0
for start in 0 500 1000 1500; do
  curl -sSL --max-time 90 \
    "https://export.arxiv.org/api/query?search_query=cat:cs.LG&start=$start&max_results=500&sortBy=submittedDate&sortOrder=descending" \
    -o "data/raw-$start.xml"
  echo "page start=$start $(wc -c < data/raw-$start.xml) bytes"
  sleep 3
done
