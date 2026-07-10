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
      `paper-ismir.md` §6 Limitations items 1, 2, 9: Cross-dataset
      validation, Human listening study, Extended Tonnetz ablation)
- [x] Required additions drafted: Limitations (subsection of §6),
      Ethics Statement, AI Usage Statement, Data & Code Availability,
      Acknowledgments

### Required before submission

**Code & checkpoints**

- [ ] Re-render References (same fix as JOSS)
- [ ] Add `authors` block (double-blind handling: keep author info
      out of `paper-ismir.md` body until camera-ready; put it in the
      submission form, not the PDF)
- [ ] Sanitise: remove any GitHub URLs or identifying language from
      `paper-ismir.md` before PDF export

**Missing experiments (placeholders marked)**

The placeholders in `paper-ismir.md` §6 Limitations cover the three
scientific must-haves for an ISMIR full paper. We split the work into
three tiers based on impact and effort:

**Tier 1 — high scientific value, addresses paper claims directly**

- [ ] **JSB Chorales cross-dataset validation** (§6 Limitations item 1).
      Train both Tonnetz and absolute-encoding models on the standard
      JSB Chorales corpus (382 four-voice Bach chorales from
      `czhuang/JSB-Chorales-dataset`, temporal resolutions quarter /
      8th / 16th). Report root ACC under free generation. The
      central question: **does the +23.7 pp Tonnetz advantage
      transfer from Hooktheory pop to Bach chorales, or is it an
      artefact of the pop-music training distribution?** Expected
      effort: 4–6 weeks (data prep, retraining both models, eval).
- [ ] **Wikifonia + AutoHarmonizer head-to-head** (§6 Limitations
      item 1, follow-up). Train Tonnetz model on Wikifonia (4 689
      lead sheets, same corpus as AutoHarmonizer's published 31.4 %
      FG accuracy). Compare root ACC against AutoHarmonizer's
      reported number using identical evaluation protocol. If we
      beat 31.4 %, cite AutoHarmonizer as the strongest
      published baseline. Expected effort: 3–4 weeks.
- [ ] **MUSHRA-style listening study** (§6 Limitations item 2). The
      paper's largest gap is the absence of subjective evaluation.
      Use **ITU-R BS.1534-3 (MUSHRA)** methodology:
      - Stimuli: 8–10 melodies × {Chord-GPT, AutoHarmonizer, ground
        truth, hidden reference, low-anchor} conditions.
      - Listeners: N = 15–20 (music students / amateur
        instrumentalists with intermediate+ theory).
      - Procedure: 0–100 continuous rating, hidden reference + low
        anchor, post-hoc screen listeners who rate hidden reference
        below 90 (MUSHRA disqualification rule).
      - Analysis: paired t-test, Cohen's d.
      - Tools: [webMUSHRA](https://github.com/audiolabs/webMUSHRA)
        (browser-based, no custom GUI needed).
      Expected effort: 6–8 weeks (IRB approval + recruitment + data
      collection + analysis).

**Tier 2 — architectural ablations (§6 Limitations item 9)**

- [ ] **Extended Tonnetz ablation**. Train four variants on Hooktheory
      with identical hyperparameters and architecture, differing only
      in which Tonnetz coordinates are tokenised:
      | Variant | Vocab | Tests |
      |:--|--:|:--|
      | F only | 13 | cycle-of-fifths geometry alone |
      | F + C | 65 | the (F, C) plane without quality |
      | F + Q | 208 | without the C coordinate (Neo-Riemannian R) |
      | F + C + Q | 1 040 | full model (current) |
      Expected: F+Q to underperform on minor-key progressions (C
      encodes parallel/relative minor); F-only to underperform
      everywhere. Add Table (replace placeholder Table) and a 2D
      Tonnetz visualisation figure with predicted transitions plotted
      as arrows. Effort: 3–4 weeks.
- [ ] **Model scaling sweep**. Train three configurations with
      different parameter counts:
      | Config | Layers | Heads | Emb | Approx params |
      |:--|--:|--:|--:|--:|
      | Tiny | 2 | 2 | 64 | ~150 K |
      | Current | 4 | 4 | 128 | ~967 K |
      | Large | 6 | 6 | 256 | ~5 M |
      Train all three on Hooktheory, plot TF accuracy / FG root ACC /
      VL against parameter count. Directly probes the "compact
      language" hypothesis in §5 Discussion. Effort: 2–3 weeks.

**Tier 3 — polish (nice to have, not blocking)**

- [ ] **DeepBach comparison**. Run trained Tonnetz model on JSB
      Chorales test split and compare against DeepBach's published
      ~50 % accuracy on the same corpus. Effort: 1 week.
- [ ] **AccoMontage2 comparison**. Cite the AccoMontage2 paper
      (Chinese harmonization+arrangement system with published
      listening test) as a methodological reference for MUSHRA design
      and as a peer system to compare against. Effort: half a day.

**Optional follow-ups**

- [ ] **Modulation handling**. Add a key-change token (e.g.,
      AutoHarmonizer's `<KEY_CHANGE>` marker) to support mid-song
      modulations. Removes one explicit limitation. Effort: 2–3
      weeks.
- [ ] **Genre robustness**. Test on stratified Hooktheory subsets
      (pre-2000 vs post-2010; major-key only vs minor-key only). No
      new training required, just sliced evaluation. Effort: 1 week.

**Writing**

- [ ] Verify page budget fits ISMIR template (6 pages scientific
      content + N pages for references / ethics / AI usage /
      acknowledgements; ethics + AI usage do NOT count toward the 6)
- [ ] Convert `[@key]` citations to the chosen bibliography style
      (ISMIR 2025 used a custom ACM-style; check ISMIR 2027 template
      when published)
- [ ] Replace the two `[TODO: Zenodo DOI]` placeholders in
      `paper-joss.md` with the actual DOI after Zenodo upload
- [ ] Final read-through: ensure §6 Limitations' 9 items match the
      experimental coverage (no claim without supporting result)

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
| 2026-08 | JSB Chorales cross-dataset training running (Tier 1); GitHub repo flipped to private for double-blind prep |
| 2026-09 | JSB results in; Wikifonia training running; MUSHRA study designed + listeners recruited |
| 2026-10 | AutoHarmonizer comparison complete; MUSHRA data collection; Extended Tonnetz ablation (Tier 2); scaling sweep running |
| 2026-11 | All Tier 1 + Tier 2 results integrated into `paper-ismir.md`; first full draft with numbers in place |
| 2026-12 | Internal review; paper tightened to 6-page scientific budget |
| 2027-01 | Pre-submission sanity check with external reader (an ISMIR-aware collaborator if available) |
| 2027-02 | Camera-ready practice run (timing the abstract deadline) |
| 2027-03 | Final draft, supplementary material (audio samples + Tonnetz visualisations) prepared |
| **2027-04** | **Submit to ISMIR 2027** (double-blind PDF, GitHub repo private, supp material without GitHub URL) |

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

These are directions beyond the current ISMIR 2027 submission. They
are not required for camera-ready but several could become follow-up
papers or thesis chapters.

### Subjective evaluation methodology

The MUSHRA-style listening study (§6.2) is the most novel
contribution we can add, but it is also the most expensive. A
broader follow-up could formalise the **metric–perception gap** in
melody harmonisation: which computational metrics (CTnCTR, PCS,
JSD, VL) actually predict listener preference, and which are
misleading. This is open ground in MIR and would be a contribution
in its own right.

### Model scaling and the compact-language hypothesis

The scaling sweep (Tier 2) will tell us whether the ~1 M parameter
configuration is in the right regime. A follow-up paper could map
out the full scaling curve on multiple datasets (Hooktheory, JSB,
Wikifonia) and quantify "how small is small enough?" for music
generation. This would generalise the "compact language" argument
currently buried in §5 Discussion into a standalone empirical claim.

### Tonnetz-aware loss

Current model uses standard cross-entropy over the chord vocabulary.
An alternative: add a loss term that penalises predicted chord positions
that are "far" in Tonnetz space from the previous chord (encourages
smooth voice leading). The §4.7 task-grounded evaluation already
shows that the model achieves *better* voice leading than ground
truth without this loss; a follow-up could test whether an explicit
loss term helps or hurts. Risk: it might over-constrain the model
into too-strict voice leading, killing the cadential motion that
makes GT interesting.

### Multi-key training

Mix in some songs with mid-song modulations. The current model assumes
one tonic per song; modulation would require a key-change token (e.g.,
AutoHarmonizer's `<KEY_CHANGE>` marker). The Tonnetz encoding makes
this particularly natural — a key change is just an additive shift
in (F, C) space.

### Continuous Tonnetz

Replace the discrete 13×5×16 token grid with a continuous (F, C, Q)
embedding. The chord token becomes a learned linear projection of these
coordinates. This combines the geometric inductive bias of Tonnetz
with the representational flexibility of continuous embeddings, à
la Aminian et al. 2020 (which used 20-D MDS embeddings for
*next-chord* prediction but for a predictive LSTM, not a generative
Transformer). More flexible, but harder to decode back to MIDI.

### Decoder-only → encoder-decoder

Currently a single decoder sees the melody as conditioning. An
encoder-decoder (encoder for melody, decoder for chord progression)
might allow better generalisation across keys and longer contexts,
especially when the decoder's self-attention budget is split
between melody recall and chord prediction. The risk is increased
parameter count, which would undercut the "compact language"
narrative.

### Cross-cultural corpora

Hooktheory is overwhelmingly Anglophone pop. Wikifonia adds some
jazz and Latin. JSB Chorales adds Baroque counterpoint. A
cross-cultural study (e.g., adding traditional Chinese or Indian
melodies) would stress-test the Tonnetz encoding's universality
as a music-theoretic prior versus a Western-common-practice
artefact.

---

## Quick links

- Submission timeline overview: this file
- JOSS submission gates: https://joss.readthedocs.io/en/latest/submitting.html
- JOSS 2026 scope update: https://blog.joss.theoj.org/2026/01/preparing-joss-for-a-generative-ai-future
- ISMIR past-conference proceedings: https://ismir.net/conferences/