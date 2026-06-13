# scikit-learn Documentation Repository - Curated Local Notes

Source ID: `sklearn_docs_repo`
Source URL: https://github.com/scikit-learn/scikit-learn/tree/main/doc
Evidence status: ingested_text

The scikit-learn repository documentation tree exposes the clean `.rst` sources that back the rendered user guide. This is a better ingestion target than rendered HTML when the goal is deterministic, low-noise evidence extraction.

Implementation rule: prefer direct repository documentation for stable sections on pipelines, preprocessing, model selection, and estimator API contracts. Use curated local notes when mirroring the full documentation tree is unnecessary or brittle.