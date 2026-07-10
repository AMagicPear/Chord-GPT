# Roadmap

> Current focus: **dual-track publication** —
> JOSS (software paper, rolling) **and** ISMIR 2027 (research paper, ≈2027-04 deadline).
> See `paper-joss.md` and `paper-ismir.md` for the two paper drafts.
> `paper.md` has been removed (content was rolled into `paper-ismir.md`
> and `paper-joss.md`).

---

## Status overview

| Phase | Description | Status | Branch |
|:--|:--|:--|:--|
| 0 | Rewrite broken baseline into clean minGPT | Done | `main` |
| 1 | Melody-conditioned chord generation | Done | `main` |
| 2 | Unified model + MIDI loader + multi-metre | Done | `main` |
| 3 | Tonnetz-relative encoding + key anchoring | Done | `tonnetz-embedding` |
| 4 | **JOSS software paper** (rolling) | **Active** | `paper-joss` |
| 5 | **ISMIR 2027 research paper** (≈2027-04 deadline) | **Active** | `paper-ismir` |
| 6 | Piano-roll web UI (planned) | — | — |
| 7 | Audio input via Spotify Basic Pitch (planned) | — | — |

---

## Why two papers, in this order

`CITATION.cff` was originally set to target JOSS. After a closer look at
the original `paper.md`, we realised it is already in **standard
conference-paper format** (Abstract / Introduction / Related Work /
Method / Experiments / Discussion / Conclusion) and the strongest
research claim — the 23× amplification of the Tonnetz advantage under
free generation — is exactly the kind of finding ISMIR rewards.

JOSS and ISMIR are different article types:

- **JOSS** asks "is this software well-built, documented, and useful
  for research?" — focus on **design, testing, reproducibility, AI
  usage disclosure**.
- **ISMIR** asks "is this a substantive, novel, reusable scientific
  contribution?" — focus on **method, ablations, comparisons, human
  evaluation**.

JOSS *explicitly* permits co-publication with a methods paper (see
[joss.readthedocs.io](https://joss.readthedocs.io/en/latest/submitting.html#co-publication-of-science-methods-and-software));
ISMIR allows prior software-description papers as long as the research
paper brings new content. So the strategy is:

1. **Submit JOSS first** (rolling, low risk, fast turnaround).
2. **Submit ISMIR 2027 next**, citing the JOSS paper in the
   Acknowledgments, with extended experiments added on top.
3. In the ISMIR cover letter, disclose the JOSS submission as a
   related publication.

This gives Chord-GPT two indexed citations and surfaces the project to
both the software-sustainability and the music-IR communities.

---

## Phase 4: JOSS track (active, ≈1-2 weeks to submit)

**Goal**: ship a polished JOSS submission by `paper-joss.md` and pass
the pre-review screening gates.

### Done

- [x] Identify JOSS submission requirements
- [x] Identify JOSS 2026 scope update (human creativity + AI usage)
- [x] Identify co-publication policy (explicitly allowed)
- [x] Draft JOSS-format paper at `paper-joss.md`
- [x] Identify that the original `paper.md` was already ISMIR-friendly
- [x] Draft ISMIR-format paper at `paper-ismir.md` with placeholders
      for missing experiments

### Required before submission (1-2 weeks)

- [ ] **Authors block** in `paper-joss.md` (name, affiliation, ORCID,
      contact email). The current `CITATION.cff` lists
      `https://orcid.org/0000-0000-0000-0000` which is a placeholder.
- [ ] **Render References**: `paper-joss.md` currently has an empty
      `## References` heading. Run `pandoc --cite --bibliography=paper.bib`
      or hand-render the 19 entries from `paper.bib`.
- [ ] **Statement of Need** section (the most important JOSS section
      we are missing — explains why the *research community* needs
      this software). Draft is in `paper-joss.md`; needs author review.
- [ ] **AI Usage Disclosure** (mandatory under JOSS 2026 policy).
      Disclose use of ChatGPT/Copilot for any code/doc generation.
- [ ] **Zenodo archive**: tag `v0.3.0` on git, upload release to
      Zenodo, get DOI, paste into `paper-joss.md` and `CITATION.cff`.
- [ ] **Verify repo hygiene**: commit history is genuine (JOSS runs
      automated checks; a repo dump is not a history), no
      registration-walled issue tracker.
- [ ] **Verify LFS checkpoints are exported**: the two
      `checkpoints/*.pt` files are LFS-tracked; Zenodo upload must
      include them as a single archive (or release as separate
      HuggingFace artefacts and link to them).
- [ ] **Final read-through** of `paper-joss.md`: check that the
      Statement of Need + State of the Field + Quality Control
      triad is the load-bearing narrative (not the 23× result,
      which belongs in ISMIR).

### Nice to have (not blocking)

- [ ] Add a `docs/USAGE.md` walk-through the JOSS reviewers can
      follow without reading code
- [ ] Add a `examples/notebook.ipynb` end-to-end demo
- [ ] Verify all 65 unit tests pass on a clean checkout
      (`pytest -q tests/`)

### Timeline (target)

- **Week 1**: Authors block + References + AI Usage Disclosure
- **Week 2**: Zenodo archive + Statement of Need final review
- **Week 2 (end)**: Submit via https://joss.theoj.org

JOSS review typically takes 3-6 months (one editor + 2 reviewers +
iterative revisions). Acceptance in time for the ISMIR 2027
submission window is realistic but not guaranteed — we will plan for
a "JOSS pending" disclosure in the ISMIR cover letter if needed.

---

## Phase 5: ISMIR 2027 track (active, ≈9 months to deadline)

**Goal**: produce a competitive research paper for **ISMIR 2027**
(deadline ≈ 2027-04, conference ≈ 2027-09-10 somewhere TBA).

### Draft status

- [x] `paper-ismir.md` created with standard conference layout
      (Abstract → Introduction → Related Work → Method → Experiments
      → Discussion → Conclusion → References)
- [x] Placeholders inserted for missing experiments (see
      `paper-ismir.md` §4.9 "Cross-dataset validation (placeholder)",
      §4.10 "Human listening study (placeholder)", §4.11 "Extended
      Tonnetz ablation (placeholder)")
- [x] Required additions drafted: Limitations (independent section),
      Ethics Statement, Data & Code Availability, Acknowledgments

### Required before submission

**Code & checkpoints**

- [ ] Re-render References (same fix as JOSS)
- [ ] Add `authors` block (double-blind handling: keep author info
      out of `paper-ismir.md` body until camera-ready; put it in the
      submission form, not the PDF)
- [ ] Sanitise: remove any GitHub URLs or identifying language from
      `paper-ismir.md` before PDF export

**Missing experiments (placeholders marked)**

- [ ] **Cross-dataset validation** (§4.9 placeholder): evaluate the
      Tonnetz model on **Wikifonia** or another lead-sheet corpus.
      If neither is available, retrain on a *stratified* subset of
      Hooktheory (e.g., split by tempo or decade) to demonstrate
      generalisation. Add Table 7.
- [ ] **Human listening study** (§4.10 placeholder): even a small
      N=15 forced-choice A/B preference test (Tonnetz output vs
      absolute baseline output) would lift the paper above the
      current fully-computational evaluation. Add Figure 3 (rating
      distributions).
- [ ] **Extended Tonnetz ablation** (§4.11 placeholder): ablate the
      F, C, and Q coordinates individually (e.g., F-only, F+C
      without Q bucketing, F+C+Q full). Add Table 8 and a 2D
      Tonnetz visualisation figure.

**Writing**

- [ ] Promote Limitations to a standalone section (currently embedded
      in the Limitations section of `paper-ismir.md`)
- [ ] Add Ethics & Broader Impact section
- [ ] Add Data & Code Availability section (link to GitHub repo
      + Zenodo + HuggingFace if checkpoints are uploaded there)
- [ ] Verify page budget fits ISMIR template (typically 6 pages
      + references; up to 8 with appendices)
- [ ] Convert `[@key]` citations to the chosen bibliography style
      (ISMIR 2025 used a custom ACM-style; check ISMIR 2027 template
      when published)

### Submission checklist

- [ ] **Cover letter** disclosing: "A software description of this
      system is currently under review at JOSS" (or "accepted at
      JOSS" if timing allows)
- [ ] **Anonymous PDF** with all author info redacted
- [ ] **Supplementary material**: code archive + audio samples +
      Tonnetz visualisation figure
- [ ] **Subject areas**: choose from ISMIR's list — likely
      "Music Generation" + "Symbolic Music Processing"

### Timeline (target)

| Month | Milestone |
|:--|:--|
| 2026-08 | Cross-dataset experiments running |
| 2026-09 | Human listening study designed, recruited |
| 2026-10 | Human study complete, all 3 placeholders filled in |
| 2026-11 | First full draft of `paper-ismir.md` |
| 2026-12 | Internal review, paper tightened to page budget |
| 2027-01 | Pre-submission sanity check with external reader |
| 2027-02 | Camera-ready practice run (timing the abstract deadline) |
| 2027-03 | Final draft, supplementary material prepared |
| **2027-04** | **Submit to ISMIR 2027** |

---

## Phase 6: Piano-roll web UI (after publication)

Goal: ship a user-facing web app where musicians can paste a MIDI file,
get a harmonised chord progression back, and tweak parameters live.

Stack candidates:
- Backend: same Python inference, FastAPI wrapper
- Frontend: React + Tone.js for playback, or a simpler Svelte app

### Open questions

- Hosting (HuggingFace Spaces? Vercel + Modal?)
- Whether to expose the model's temperature / top_k to users live
- Whether to show the Tonnetz grid visually so users understand
  what the model is doing

---

## Phase 7: Audio input (planned)

Use Spotify Basic Pitch (or similar) to extract melody from an audio
file, then feed to the same harmonize_midi.py pipeline. The only new
component is audio→MIDI transcription.

---

## Paper drafts at a glance

| File | Audience | Format | Length target | Status |
|:--|:--|:--|:--|:--|
| `paper-joss.md` | JOSS reviewers + software users | JOSS software paper (Summary / Statement of Need / State of the Field / Quality Control) | short (≈ 8-12 pages rendered) | needs authors + References + Zenodo DOI |
| `paper-ismir.md` | ISMIR reviewers | Conference paper (Abstract / Intro / Related / Method / Experiments / Discussion / Conclusion) + Limitations + Ethics + AI Usage + Data availability | 6 pages scientific content + N pages refs | needs 3 placeholder experiments (in §6 Limitations) + double-blind sanitisation |

---

## Long-term research directions

### Tonnetz-aware loss

Current model uses standard cross-entropy over the chord vocabulary.
An alternative: add a loss term that penalises predicted chord positions
that are "far" in Tonnetz space from the previous chord (encourages
smooth voice leading). This is the most musicologically meaningful
inductive bias but requires custom loss implementation.

### Multi-key training

Mix in some songs with mid-song modulations. The current model assumes
one tonic per song; modulation would require a key-change token (e.g.,
AutoHarmonizer's `<KEY_CHANGE>` marker).

### Continuous Tonnetz

Replace the discrete 13×5×16 token grid with a continuous (F, C, Q)
embedding. The chord token becomes a learned linear projection of these
coordinates. More flexible, but harder to decode back to MIDI.

### Decoder-only → encoder-decoder

Currently a single decoder sees the melody as conditioning. An
encoder-decoder (encoder for melody, decoder for chord progression)
might allow better generalisation across keys.

---

## Quick links

- Submission timeline overview: this file
- JOSS submission gates: https://joss.readthedocs.io/en/latest/submitting.html
- JOSS 2026 scope update: https://blog.joss.theoj.org/2026/01/preparing-joss-for-a-generative-ai-future
- ISMIR past-conference proceedings: https://ismir.net/conferences/