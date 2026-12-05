# AURORA research manuscript

The current [PDF](publication_v2/manuscript.pdf) reports the completed four-condition comparison: 36 classifiers and nine GANs. Its [editable source](publication_v2/manuscript.md), [aggregate results](publication_v2/paper_results.json) and [bibliography](publication_v2/references.bib) are included.

The generator samples were noise-like rather than convincing radiographs. The paper reports failed synthesis and classification trade-offs; it does not claim successful disease-preserving generation. Faculty review, data-use/ethics determinations and venue submission remain separate.

The earlier feasibility-only manuscript is preserved in `professor_review/`. Do not send that earlier version as the completed comparison. The [editable Word manuscript](publication_v2/AURORA_Research_Manuscript_Rayan_Rahman.docx) matches the PDF exported in Word.

The November draft was assembled from measured artifacts using `scripts/build_publication_manuscript.py`. Render with Pandoc and the existing bibliography; inspect the pages before distribution. [Paper Orchestra integration](orchestra/README.md) documents the earlier drafting assistance; no full literature/refinement pipeline is claimed.


The December revision documents the verified screen reconstruction. From the repository root, run `python -m scripts.reconstruct_publication_screen PATH_TO_ORIGINALS NEW_SPLIT.json` with OpenCV and NumPy available. Place the provider PNGs in the `shenzhen` and `montgomery` subdirectories. The script reproduced the recorded distances for all 206 pairs and the identities, labels, hashes and partitions for all 590 retained images with OpenCV 5.0.0. It refuses to overwrite an existing split file.

For arXiv, computer vision (cs.CV) is the closest subject match. Consult its [submission instructions](https://info.arxiv.org/help/submit/index.html) and [endorsement rules](https://info.arxiv.org/help/endorsement.html). TechRxiv is another [engineering preprint option](https://innovate.ieee.org/techrxiv_launch/). Faculty review and any local ethics determination remain for the author to obtain. Neither platform has received this manuscript from this project workflow.
