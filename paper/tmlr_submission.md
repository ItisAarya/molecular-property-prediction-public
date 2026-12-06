# TMLR submission — copy-paste sheet

Submit at <https://openreview.net/group?id=TMLR>. Upload **`paper/latex_tmlr_anon/main.pdf`**
(29 pp, anonymous). Never upload `paper/latex_tmlr/main.pdf` — that one names the author.

**TMLR is closed until 4 January 2027.** It takes an annual December break on new
submissions, so there is no form to fill before then and no Submit option on the venue page.

**Order matters.** The mirror URL is baked into the anonymous PDF, twice, so the mirror has to
exist before the PDF is built. Both steps are done: the mirror below is live and the PDF in
`paper/latex_tmlr_anon/` was rebuilt against it on 6 December 2026. If the mirror is ever
recreated, the URL changes and the PDF has to be rebuilt:

```powershell
$env:ANON_REPO_URL = "https://anonymous.4open.science/r/mpp-fusion-protocol-3EB7/"; .\venv\Scripts\python.exe -m scripts.make_latex --tmlr --anonymous
```

The build refuses to write anything if an identifying string survives, so a deanonymising PDF
cannot be produced by forgetting a step. That guard checks the LaTeX it generates; it does not
check what a mirror serves, which is a separate problem — see the anonymous code link section.

---

## Title

SMILES Notation Predicts the Label in ClinTox and BBBP: A Benchmark Leak, and What It Costs Multi-View Molecular Property Prediction

## Abstract

Background. Molecular property prediction is benchmarked on a small number of MoleculeNet datasets, and multi-view models that fuse a molecular graph, a SMILES language model and computed descriptors are proposed faster than they are independently evaluated. Benchmarks carry artefacts, and an artefact that only one model class can exploit is indistinguishable from an architectural advantage unless the evaluation is designed to separate them.

Results. We evaluated a five-rung fusion ladder, two external baselines and an earlier multi-model pipeline on eight MoleculeNet datasets under one protocol: a canonical and five seeded scaffold splits, paired comparisons with Holm correction, across-dataset tests, equivalence tests, and one fixed hyper-parameter setting for every model. The protocol surfaced a label leak. In ClinTox and BBBP the notation in which a SMILES string is written, aromatic or Kekulé, predicts the label, with AUC 1.000 for ClinTox toxicity; ClinTox was assembled from two source lists that used different conventions. Only models that read the string can exploit it. Canonicalising the strings lowered a frozen ChemBERTa model from 0.988 to 0.795 AUC on ClinTox. With the leak removed, no fusion rung outperformed a fingerprint-plus-descriptor MLP, three of eight datasets were statistically equivalent to it, and the advantage over a two-layer graph network was no longer significant across datasets. Under marginal split conformal prediction on imbalanced Tox21, three of fifteen models covered almost none of the active compounds. Retraining the descriptor MLP without class weighting, and changing nothing else, reproduced that failure, moving coverage of actives from 77.9% to 16.3% at unchanged AUC; class-conditional prediction restored it. Deterministic APS and RAPS collapsed at two classes while their randomised forms did not, and a change of accelerator moved about a quarter of single-split results by more than our practical threshold.

Conclusions. Audit how benchmark inputs are written, not only what they contain, before training a model that reads them. Report a fingerprint-plus-descriptor baseline, state which scaffold-split convention was used, and report per-class coverage on imbalanced endpoints, where marginal conformal prediction is governed by how the minority class was weighted during training rather than by the model family.

## Keywords

molecular property prediction, benchmark data leakage, conformal prediction, multi-view fusion, scaffold splits

## Anonymous code link

Mirror the **`anon/tmlr`** branch. Not `main`, and not the `v1.2.0` tag.

    https://anonymous.4open.science/r/mpp-fusion-protocol-3EB7/

`anon/tmlr` is `v1.2.0` with `paper/paper.pdf` removed. That file is a stale build of an
earlier draft, and its compressed text carries the author's name, affiliation, email, ORCID,
GitHub username and the Zenodo DOI. Anonymous GitHub redacts matched terms in the text it
serves and cannot reach text compressed inside a PDF stream, so no redaction list covers it.
A text-only leak sweep does not see it either, which is how the earlier mirror
`mpp-fusion-protocol-9BCC` passed a check while serving it. That mirror has been deleted and
now returns HTTP 410.

Redaction terms set on the mirror (the form takes one term per line, not a comma list):

    Aarya
    Sharma
    ItisAarya
    aarya007india
    0009-0003-4765-9849
    Universal College
    University of Mumbai
    22734878

Those cover the seven text files on the branch that still name the author: `.zenodo.json`,
`CITATION.cff`, `LICENSE`, `README.md`, `paper/draft.md`, `paper/latex/main.tex` and
`scripts/make_latex.py`. The branch carries zero identifying strings in any binary: 18
binaries scanned, PDFs decoded through both FlateDecode and ASCII85+Flate.

The link expires **6 May 2027** and removes its content then, five months being the maximum
on the free plan. The clock starts when the mirror is created, not when the paper is
submitted, and submission cannot happen before 4 January 2027 — so this mirror burns a month
of its life waiting, leaving about four months of review cover. A TMLR cycle with one round
of revisions can outlast that, and reviewers losing the code mid-review is a bad look.

Cheapest fix, and free: delete this mirror in early January, make a new one from `anon/tmlr`
the same way, and rebuild the PDF against the new URL with the command at the top of this
sheet. That resets the five months to the submission date. It costs two minutes because the
rebuild is scripted; the only discipline needed is to rebuild before uploading, since the URL
is baked into the PDF. Paying €10 for a link that never expires is the alternative.

Check any new mirror before submitting the link, and check binaries, not only text.

## Recommending an action editor

TMLR can desk-reject for "insufficient reviewer expertise", and a molecular-property-prediction
paper at a machine-learning venue is exactly the case that risk is written for. Pick an action
editor who works on machine learning for science, chemistry or molecules, or on evaluation and
benchmarking methodology — not a general deep-learning AE. This is the single highest-leverage
field on the submission form.

## Questions the form asks

- **Previously published or under review elsewhere?** No. A preprint does not count: TMLR's
  policy permits overlap with "preprint servers such as arXiv and bioRxiv", so posting to
  ChemRxiv first is fine, and reviewers are instructed not to search for preprints.
- **Conflicts of interest:** none.
- **Broader impact statement:** optional, and this paper does not need one. It reports a
  benchmark defect and negative architectural results; there is no dual-use or deployment risk
  to declare.

## If it is accepted

Rebuild the camera-ready with the author block shown and the OpenReview link added. `tmlr.sty`
does this through its `accepted` option; `scripts/make_latex.py` currently emits `preprint` for
the identified build, so switch that option and set `\openreview` to the review-page URL TMLR
gives you. Then the published paper carries your name — the anonymity was only ever for review.

## If it is rejected

The submission stays public on OpenReview and you are offered the choice to reveal your
identity. Decline it if you intend to revise and resubmit, because revealing precludes that.
