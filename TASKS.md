# Tasks

Every task in [`PLAN.md`](PLAN.md), by person. Each task is a GitHub issue. The [tracker issue (#1)](https://github.com/lpanfilova/prompt-injection-detection/issues/1) shows progress.

**How to take a task:**

1. Assign yourself to the issue.
2. Branch with `git switch -c p<person>/<task-id>-<name>`, for example `p2/04-classical-matrix`.
3. Open a pull request into `main` whose description says `Closes #<issue>`.
4. Merge once CI passes. If your pull request changes a contract in `PLAN.md` section 6, get a teammate to approve it first.

Tasks marked 🔴 are on the critical path, and others are waiting on them. Do them first. Tasks marked ⚪ are stretch goals.

## Roles

| Role | Owns | Name | GitHub |
|---|---|---|---|
| Person 1: Data | `data/` | _TBD at kickoff_ | |
| Person 2: Training | `training/` | Oleg Mrynskyi | |
| Person 3: Evaluation | `evaluation/` | _TBD at kickoff_ | |
| Person 4: App and cloud | `app/`, `infra/`, `.github/` | _TBD at kickoff_ | |

## Overview by day

### A · Sat Dec 12 · setup and data (by 23:30)

| ID | Task | Owner | When | Depends on |
|---|---|---|---|---|
| [T-01](https://github.com/lpanfilova/prompt-injection-detection/issues/2) 🔴 | Kickoff call: confirm roles, contracts and dataset status | Team | Sat 15:30 (30 min) | — |
| [T-02](https://github.com/lpanfilova/prompt-injection-detection/issues/3) | Everyone: accounts and local environment | Team | Sat, by 18:00 | [P4-01](https://github.com/lpanfilova/prompt-injection-detection/issues/32) |
| [P1-01](https://github.com/lpanfilova/prompt-injection-detection/issues/8) 🔴 | Get BrowseSafe++ access and confirm the dataset's fields | P1 | Sat, by 16:30 (fallback decision at 20:00) | — |
| [P1-02](https://github.com/lpanfilova/prompt-injection-detection/issues/9) 🔴 | Sample split (~1,000 pairs) + synthetic fixture in the shared format | P1 | Sat, by 19:00 | [P1-01](https://github.com/lpanfilova/prompt-injection-detection/issues/8), [P4-01](https://github.com/lpanfilova/prompt-injection-detection/issues/32) |
| [P1-03](https://github.com/lpanfilova/prompt-injection-detection/issues/10) 🔴 | Full data preparation: clean, group-split, leakage checks, token lengths | P1 | Sat, by 23:30 | [P1-01](https://github.com/lpanfilova/prompt-injection-detection/issues/8), [P1-02](https://github.com/lpanfilova/prompt-injection-detection/issues/9) |
| [P2-01](https://github.com/lpanfilova/prompt-injection-detection/issues/14) | Merge the pilot (runs A–C) and publish its results | P2 | Sat, by 16:00 | — |
| [P2-02](https://github.com/lpanfilova/prompt-injection-detection/issues/15) | AGENTS.md: shared rules for everyone's coding agents | P2 | Sat, by 17:30 | — |
| [P2-03](https://github.com/lpanfilova/prompt-injection-detection/issues/16) 🔴 | Detector interface (load_detector) + placeholder v0 model on the Hub | P2 | Sat, by 19:00 | [P4-01](https://github.com/lpanfilova/prompt-injection-detection/issues/32) |
| [P2-10](https://github.com/lpanfilova/prompt-injection-detection/issues/23) | Outside baseline: off-the-shelf Sentinel-Laya (+ zero-shot Qwen rerun) | P2 | Sat, 20:00–23:30 (before the overnight Qwen run) | [P1-02](https://github.com/lpanfilova/prompt-injection-detection/issues/9) |
| [P3-01](https://github.com/lpanfilova/prompt-injection-detection/issues/25) | Chart library (plots.py), built on the pilot predictions | P3 | Sat, by 21:00 | [P2-01](https://github.com/lpanfilova/prompt-injection-detection/issues/14) |
| [P3-02](https://github.com/lpanfilova/prompt-injection-detection/issues/26) | CRISP-DM Business Understanding + success criteria | P3 | Sat evening, by 23:00 | — |
| [P4-01](https://github.com/lpanfilova/prompt-injection-detection/issues/32) 🔴 | Hugging Face org + repos + token + HF_TOKEN GitHub secret | P4 | Sat, by 17:00 | — |
| [P4-02](https://github.com/lpanfilova/prompt-injection-detection/issues/33) | Streamlit app skeleton (6 pages) with a placeholder detector | P4 | Sat, by 20:00 | — |
| [P4-03](https://github.com/lpanfilova/prompt-injection-detection/issues/34) 🔴 | Deploy the app on Streamlit Community Cloud (public URL) | P4 | Sat: deployed with v0 by 23:30, switched to v1 Sun 09:00 | [P2-03](https://github.com/lpanfilova/prompt-injection-detection/issues/16), [P2-05](https://github.com/lpanfilova/prompt-injection-detection/issues/18), [P4-02](https://github.com/lpanfilova/prompt-injection-detection/issues/33) |

### B · Sun Dec 13 AM · models and integration (by 12:00)

| ID | Task | Owner | When | Depends on |
|---|---|---|---|---|
| [P1-04](https://github.com/lpanfilova/prompt-injection-detection/issues/11) | EDA charts and findings | P1 | Sat night or Sun, by 11:00 | [P1-03](https://github.com/lpanfilova/prompt-injection-detection/issues/10) |
| [P1-05](https://github.com/lpanfilova/prompt-injection-detection/issues/12) | Augmentation (training split only) + injection spans | P1 | Sun, 08:00–11:00 | [P1-03](https://github.com/lpanfilova/prompt-injection-detection/issues/10) |
| [P2-04](https://github.com/lpanfilova/prompt-injection-detection/issues/17) 🔴 | Classical comparison: LR / NB / SVM × word/char TF-IDF × Markdown/HTML × with/without augmentation | P2 | Start Sat 19:30 on the sample split, full run overnight, done Sun 09:00 | [P1-02](https://github.com/lpanfilova/prompt-injection-detection/issues/9), [P2-03](https://github.com/lpanfilova/prompt-injection-detection/issues/16) |
| [P2-05](https://github.com/lpanfilova/prompt-injection-detection/issues/18) 🔴 | Tuning with pair-grouped CV + publish v1 | P2 | Sun: v1 by 09:00, tuning until 11:00 | [P1-03](https://github.com/lpanfilova/prompt-injection-detection/issues/10), [P2-04](https://github.com/lpanfilova/prompt-injection-detection/issues/17) |
| [P2-06](https://github.com/lpanfilova/prompt-injection-detection/issues/19) | Compute and save Qwen3.5-0.8B-Base features overnight, upload to the dataset repo | P2 | Start Sat by 23:30, runs overnight, uploaded by Sun 08:00 | [P1-03](https://github.com/lpanfilova/prompt-injection-detection/issues/10) |
| [P2-07](https://github.com/lpanfilova/prompt-injection-detection/issues/20) | PyTorch classifier head on Qwen features + ablations (TensorBoard) | P2 | Sun, 08:00–11:30 | [P2-06](https://github.com/lpanfilova/prompt-injection-detection/issues/19) |
| [P2-08](https://github.com/lpanfilova/prompt-injection-detection/issues/21) 🔴 | Pick the final model, fix the threshold, publish final + final-qwen | P2 | Sun, due 12:00 | [P2-05](https://github.com/lpanfilova/prompt-injection-detection/issues/18), [P2-07](https://github.com/lpanfilova/prompt-injection-detection/issues/20) |
| [P3-03](https://github.com/lpanfilova/prompt-injection-detection/issues/27) 🔴 | evaluate.py: all metrics + charts + TensorBoard eval dashboards | P3 | On v0 by Sat 23:30, on v1 by Sun 10:00 | [P1-02](https://github.com/lpanfilova/prompt-injection-detection/issues/9), [P2-03](https://github.com/lpanfilova/prompt-injection-detection/issues/16), [P2-05](https://github.com/lpanfilova/prompt-injection-detection/issues/18), [P3-01](https://github.com/lpanfilova/prompt-injection-detection/issues/25) |
| [P3-04](https://github.com/lpanfilova/prompt-injection-detection/issues/28) | Ablation and tuning charts | P3 | Sun, 09:00–12:00 | [P2-04](https://github.com/lpanfilova/prompt-injection-detection/issues/17), [P2-05](https://github.com/lpanfilova/prompt-injection-detection/issues/18), [P2-07](https://github.com/lpanfilova/prompt-injection-detection/issues/20) |
| [P4-04](https://github.com/lpanfilova/prompt-injection-detection/issues/35) 🔴 | GitHub Actions: pipeline.yml (prepare → train → evaluate → publish) + ci.yml | P4 | Fixture run Sat by 23:30, full run Sun by 12:00 | [P1-02](https://github.com/lpanfilova/prompt-injection-detection/issues/9), [P1-03](https://github.com/lpanfilova/prompt-injection-detection/issues/10), [P2-03](https://github.com/lpanfilova/prompt-injection-detection/issues/16), [P3-03](https://github.com/lpanfilova/prompt-injection-detection/issues/27), [P4-01](https://github.com/lpanfilova/prompt-injection-detection/issues/32) |
| [P4-05](https://github.com/lpanfilova/prompt-injection-detection/issues/36) | TensorBoard dashboards on the Hugging Face model repo | P4 | Sun, 09:00–11:00 | [P3-03](https://github.com/lpanfilova/prompt-injection-detection/issues/27), [P4-04](https://github.com/lpanfilova/prompt-injection-detection/issues/35) |

### C · Sun Dec 13 PM · results, write-up, submit (by 22:00)

| ID | Task | Owner | When | Depends on |
|---|---|---|---|---|
| [T-03](https://github.com/lpanfilova/prompt-injection-detection/issues/4) | Report: assemble README.md with all rubric sections | Team | Sun: sections by 17:00, assembled by 19:30 | [P1-06](https://github.com/lpanfilova/prompt-injection-detection/issues/13), [P2-09](https://github.com/lpanfilova/prompt-injection-detection/issues/22), [P3-07](https://github.com/lpanfilova/prompt-injection-detection/issues/31), [P4-08](https://github.com/lpanfilova/prompt-injection-detection/issues/39) |
| [T-04](https://github.com/lpanfilova/prompt-injection-detection/issues/5) | Slide deck (.pptx + .pdf) for the presentation video | Team | Sun, by 18:00 (P3 coordinates) | [P3-06](https://github.com/lpanfilova/prompt-injection-detection/issues/30) |
| [T-05](https://github.com/lpanfilova/prompt-injection-detection/issues/6) | Demo video (10–12 min): record segments, stitch, upload | Team | Sun, 18:00–21:00 (P4 stitches) | [T-04](https://github.com/lpanfilova/prompt-injection-detection/issues/5), [P4-06](https://github.com/lpanfilova/prompt-injection-detection/issues/37), [P4-07](https://github.com/lpanfilova/prompt-injection-detection/issues/38) |
| [T-06](https://github.com/lpanfilova/prompt-injection-detection/issues/7) 🔴 | Final submission checklist | Team | Sun, by 22:00 (deadline 23:59) | [T-03](https://github.com/lpanfilova/prompt-injection-detection/issues/4), [T-05](https://github.com/lpanfilova/prompt-injection-detection/issues/6) |
| [P1-06](https://github.com/lpanfilova/prompt-injection-detection/issues/13) | Write-up: Data section, CRISP-DM data phases, slides, video | P1 | Sun, 13:00–17:00 | [P1-04](https://github.com/lpanfilova/prompt-injection-detection/issues/11), [P1-05](https://github.com/lpanfilova/prompt-injection-detection/issues/12) |
| [P2-09](https://github.com/lpanfilova/prompt-injection-detection/issues/22) | Write-up: design-decisions text, Related Work, Methods, CRISP-DM Modeling, slides, video | P2 | Sun: design-decisions text by 13:00, the rest by 17:00 | [P2-08](https://github.com/lpanfilova/prompt-injection-detection/issues/21) |
| [P2-11](https://github.com/lpanfilova/prompt-injection-detection/issues/24) ⚪ | Stretch: LoRA fine-tuning (default: Future Work paragraph only) | P2 | Cut (Future Work paragraph only) | [P2-08](https://github.com/lpanfilova/prompt-injection-detection/issues/21) |
| [P3-05](https://github.com/lpanfilova/prompt-injection-detection/issues/29) | Error analysis + generalization (unseen domains, unseen attack types) | P3 | Sun, 10:00–14:00 | [P1-03](https://github.com/lpanfilova/prompt-injection-detection/issues/10), [P2-04](https://github.com/lpanfilova/prompt-injection-detection/issues/17) |
| [P3-06](https://github.com/lpanfilova/prompt-injection-detection/issues/30) 🔴 | Final test evaluation (run once) + bootstrap confidence intervals | P3 | Sun, 12:00–14:00 (after P2-08) | [P2-08](https://github.com/lpanfilova/prompt-injection-detection/issues/21), [P3-03](https://github.com/lpanfilova/prompt-injection-detection/issues/27) |
| [P3-07](https://github.com/lpanfilova/prompt-injection-detection/issues/31) | Write-up: Introduction, Experiments & Results, CRISP-DM Evaluation, slides, video | P3 | Sun, 13:00–17:00 | [P3-02](https://github.com/lpanfilova/prompt-injection-detection/issues/26), [P3-04](https://github.com/lpanfilova/prompt-injection-detection/issues/28), [P3-05](https://github.com/lpanfilova/prompt-injection-detection/issues/29), [P3-06](https://github.com/lpanfilova/prompt-injection-detection/issues/30) |
| [P4-06](https://github.com/lpanfilova/prompt-injection-detection/issues/37) | App content: metrics, experiments explorer, design decisions, data, how to rerun | P4 | Sun, 09:00–15:00 | [P1-04](https://github.com/lpanfilova/prompt-injection-detection/issues/11), [P2-08](https://github.com/lpanfilova/prompt-injection-detection/issues/21), [P2-09](https://github.com/lpanfilova/prompt-injection-detection/issues/22), [P3-03](https://github.com/lpanfilova/prompt-injection-detection/issues/27), [P3-06](https://github.com/lpanfilova/prompt-injection-detection/issues/30), [P4-03](https://github.com/lpanfilova/prompt-injection-detection/issues/34) |
| [P4-07](https://github.com/lpanfilova/prompt-injection-detection/issues/38) 🔴 | End-to-end test from a clean state + deployed latency | P4 | Sun, 12:00–15:00 (after P2-08) | [P2-08](https://github.com/lpanfilova/prompt-injection-detection/issues/21), [P4-03](https://github.com/lpanfilova/prompt-injection-detection/issues/34), [P4-04](https://github.com/lpanfilova/prompt-injection-detection/issues/35) |
| [P4-08](https://github.com/lpanfilova/prompt-injection-detection/issues/39) | Write-up: Deployment section, CRISP-DM Deployment + overview, slides, video | P4 | Sun, 13:00–17:00 | [P4-07](https://github.com/lpanfilova/prompt-injection-detection/issues/38) |

### Critical path

[P4-01](https://github.com/lpanfilova/prompt-injection-detection/issues/32) → [P1-02](https://github.com/lpanfilova/prompt-injection-detection/issues/9) → [P1-03](https://github.com/lpanfilova/prompt-injection-detection/issues/10) → [P2-04](https://github.com/lpanfilova/prompt-injection-detection/issues/17) → [P2-05](https://github.com/lpanfilova/prompt-injection-detection/issues/18) → [P2-08](https://github.com/lpanfilova/prompt-injection-detection/issues/21) → [P3-06](https://github.com/lpanfilova/prompt-injection-detection/issues/30) → [T-03](https://github.com/lpanfilova/prompt-injection-detection/issues/4) → [T-05](https://github.com/lpanfilova/prompt-injection-detection/issues/6) → [T-06](https://github.com/lpanfilova/prompt-injection-detection/issues/7)

### Sync points

| When (Pacific) | Meeting | Must be done by then |
|---|---|---|
| Sat 15:30 | **Kickoff**, 30 min (T-01) | Everyone has skimmed `PLAN.md`; roles, contracts and the Hugging Face org confirmed |
| Sat 20:00 | **Dataset decision** | BrowseSafe++ access and sample split exist, or we switch to BrowseSafe-Bench. `v0` published. Hugging Face repos ready |
| Sat 23:30 | Night handoff | Full splits uploaded. Overnight jobs started (full classical run, Qwen features). App live with `v0`. Pipeline ran on the fixture |
| Sun 09:00 | Morning sync | `v1` published and evaluated. Qwen features uploaded |
| Sun 12:00 | **Final model handoff** | `final` and `final-qwen` published with thresholds fixed. Full pipeline run done |
| Sun 14:00 | **Experiment freeze** | Test results final. Writing starts |
| Sun 18:00 | Recording | Report sections and slides done. Everyone records |
| Sun 22:00 | **Submit** | Final checklist done. The time until 23:59 is buffer |

---

## Person 1 · Data (`data/`)

### P1-01 🔴 · Get BrowseSafe++ access and confirm the dataset's fields

**When:** Sat, by 16:30 (fallback decision at 20:00) · **Depends on:** nothing; start now · **Unblocks:** [P1-02](https://github.com/lpanfilova/prompt-injection-detection/issues/9), [P1-03](https://github.com/lpanfilova/prompt-injection-detection/issues/10) · **Issue:** [#8](https://github.com/lpanfilova/prompt-injection-detection/issues/8) · **Plan:** §2, §6.2, §15

- Log in to Hugging Face and request or accept access on the BrowseSafe++ dataset page.
- Once access is granted, stream a few hundred rows and confirm:
  - The number of pages and pairs.
  - Which splits exist, and which of them have labels.
  - The field names for Markdown, HTML, label, pair, domain and attack type, and how each maps to our columns in `PLAN.md` section 6.2.
  - The license terms on redistribution.
- Post a short summary as a comment here and in the team chat.
- **If access isn't granted by 20:00 on Saturday,** switch the team to the public fallback, BrowseSafe-Bench (HTML only), and tell everyone.

**Done when:**

- [ ] Access confirmed, or the fallback announced
- [ ] Summary comment posted, mapping the dataset's fields to our columns

### P1-02 🔴 · Sample split (~1,000 pairs) + synthetic fixture in the shared format

**When:** Sat, by 19:00 · **Depends on:** [P1-01](https://github.com/lpanfilova/prompt-injection-detection/issues/8), [P4-01](https://github.com/lpanfilova/prompt-injection-detection/issues/32) · **Unblocks:** [P1-03](https://github.com/lpanfilova/prompt-injection-detection/issues/10), [P2-04](https://github.com/lpanfilova/prompt-injection-detection/issues/17), [P2-10](https://github.com/lpanfilova/prompt-injection-detection/issues/23), [P3-03](https://github.com/lpanfilova/prompt-injection-detection/issues/27), [P4-04](https://github.com/lpanfilova/prompt-injection-detection/issues/35) · **Issue:** [#9](https://github.com/lpanfilova/prompt-injection-detection/issues/9) · **Plan:** §6.2

Unblock everyone before the full data is ready:

- Write a first `data/prepare.py` with a `--max-pairs` option, using the columns in `PLAN.md` section 6.2 exactly.
- Produce a **sample split of about 1,000 pairs**, split by `pair_id`, and upload it to the dataset repo under `splits/sample/`.
- Create `data/fixtures/tiny.parquet` with about 20 **synthetic** pairs in the same columns, and commit it.
  - Write these pages yourself, or have an agent write them. Each injected twin hides an instruction somewhere: an HTML comment, a `display:none` div, white-on-white text, or the end of a Markdown page.
  - Never commit real BrowseSafe++ rows. The repo is public.
- Add a `pytest` test that checks the columns and that no pair is split across splits, using the fixture.

**Done when:**

- [ ] `splits/sample/{train,val,test}.parquet` on the dataset repo
- [ ] `data/fixtures/tiny.parquet` committed, with its columns test passing
- [ ] Teammates told in chat

### P1-03 🔴 · Full data preparation: clean, group-split, leakage checks, token lengths

**When:** Sat, by 23:30 · **Depends on:** [P1-01](https://github.com/lpanfilova/prompt-injection-detection/issues/8), [P1-02](https://github.com/lpanfilova/prompt-injection-detection/issues/9) · **Unblocks:** [P1-04](https://github.com/lpanfilova/prompt-injection-detection/issues/11), [P1-05](https://github.com/lpanfilova/prompt-injection-detection/issues/12), [P2-05](https://github.com/lpanfilova/prompt-injection-detection/issues/18), [P2-06](https://github.com/lpanfilova/prompt-injection-detection/issues/19), [P3-05](https://github.com/lpanfilova/prompt-injection-detection/issues/29), [P4-04](https://github.com/lpanfilova/prompt-injection-detection/issues/35) · **Issue:** [#10](https://github.com/lpanfilova/prompt-injection-detection/issues/10) · **Plan:** §6.2, §6.6

Build `python -m data.prepare`:

- **Loading and cleaning**
  - Load the Markdown and HTML, **reading only the columns you need. Never load `screenshot`** (it's 97% of the 39 GB). Example code and the column mapping are in the comment on #8.
  - Normalize text encoding.
  - **Keep HTML comments, hidden elements and attributes.** Attacks hide there.
  - Drop empty pages and exact duplicates.
  - Check that every pair has exactly one benign page and one injected page.
  - Set `attack_type="none"` on benign pages.
- **Splits**
  - Validation and test get 1,000 pairs each, training gets the rest. Use seed 42.
  - **Split by group:** keep both pages of a pair together, and also keep together any pairs that share a `title` or `benign_task` (some reuse a page template).
  - Keep `attack_type` balanced where possible.
  - Never use `title`, `benign_task` or `expected_outcome` as model inputs (see #8).
  - **Assert** that no `pair_id`, `entry_id` or identical text appears in more than one split.
- **Lengths**
  - Measure characters and Qwen tokens for Markdown and HTML, using the `Qwen/Qwen3.5-0.8B-Base` tokenizer.
  - Post the median, 95th percentile and maximum as a comment here. P2 uses them to set input budgets.
- **Output**
  - Write `manifest.json` with row and label counts and the SHA-256 hash of each file.
  - Upload everything to the dataset repo under `splits/v1/`.
- Give the command `--help` text and docstrings.

**Done when:**

- [ ] `splits/v1/` (train, val, test, manifest) on the dataset repo
- [ ] Leakage assertions pass
- [ ] Token-length comment posted for Markdown and HTML

### P1-04 · EDA charts and findings

**When:** Sat night or Sun, by 11:00 · **Depends on:** [P1-03](https://github.com/lpanfilova/prompt-injection-detection/issues/10) · **Unblocks:** [P1-06](https://github.com/lpanfilova/prompt-injection-detection/issues/13), [P4-06](https://github.com/lpanfilova/prompt-injection-detection/issues/37) · **Issue:** [#11](https://github.com/lpanfilova/prompt-injection-detection/issues/11) · **Plan:** §8 (charts 1–7)

Build `python -m data.eda --in data/processed --out data/eda`, which writes PNGs (150 dpi, with titles and axis labels):

1. Class balance, and attack-type counts per split.
2. The top 20 domains, and domain overlap across splits.
3. Page length in characters and Qwen tokens, Markdown vs. HTML, on a log scale.
4. Where the injection sits within the page (relative position).
5. The most distinctive n-grams in benign vs. injected pages, by χ².
6. Proof of no leakage: groups that overlap between splits (should be zero).
7. What augmentation added: rows per technique (after P1-05).

Also write `data/eda/FINDINGS.md` with 5–10 bullet points. These feed the report and the CRISP-DM Data Understanding write-up.

**Done when:**

- [ ] Charts 1–6 committed in `data/eda/` (chart 7 follows P1-05)
- [ ] `FINDINGS.md` written

### P1-05 · Augmentation (training split only) + injection spans

**When:** Sun, 08:00–11:00 · **Depends on:** [P1-03](https://github.com/lpanfilova/prompt-injection-detection/issues/10) · **Unblocks:** [P1-06](https://github.com/lpanfilova/prompt-injection-detection/issues/13) · **Issue:** [#12](https://github.com/lpanfilova/prompt-injection-detection/issues/12) · **Plan:** §6.2, §7.2

Build `python -m data.augment`:

- **Injected text:** BrowseSafe++ already provides it in `injection_text_fragments_json` (see #8), so there's no need to compare pages. Store it as `injection_span`, and use it for the techniques below. P2 can also use it to label Qwen windows.
- **Techniques.** Tag each new row in the `augmentation` column and record its `source_entry_id`. **Do 1 and 3 first. 2 and 4 are optional if time allows:**
  1. `relocate`: move the injected text elsewhere in the page (start, middle, end, or inside an HTML comment).
  2. `transplant`: insert the injected text into a different benign training page to make a new injected page, and keep the original benign page. Derive the new `pair_id` from the source pair so it stays in training.
  3. `obfuscate`: change letter case and spacing, add zero-width characters, or wrap the text in a hidden element.
  4. Optional: `hard_negative`, a benign page containing text that looks like an instruction but isn't one.
- Make the number of added rows configurable. The default adds 50% more injected pages, with benign pages added to keep the classes balanced.
- **Assert** that validation and test are unchanged, by comparing their hashes with the manifest.
- Upload `splits/v1/train_augmented.parquet`, which holds the original training rows plus the new ones, and update the manifest.

**Done when:**

- [ ] `train_augmented.parquet` on the dataset repo, with `augmentation` and `source_entry_id` columns
- [ ] Hashes confirm validation and test are unchanged
- [ ] EDA chart 7 committed

### P1-06 · Write-up: Data section, CRISP-DM data phases, slides, video

**When:** Sun, 13:00–17:00 · **Depends on:** [P1-04](https://github.com/lpanfilova/prompt-injection-detection/issues/11), [P1-05](https://github.com/lpanfilova/prompt-injection-detection/issues/12) · **Unblocks:** [T-03](https://github.com/lpanfilova/prompt-injection-detection/issues/4) · **Issue:** [#13](https://github.com/lpanfilova/prompt-injection-detection/issues/13) · **Plan:** §10, §11

- **Report:** the Data section (10%) and a preprocessing paragraph for Methods.
- **CRISP-DM:** `docs/crisp-dm/02-data-understanding.md` and `docs/crisp-dm/03-data-preparation.md`.
- **Figures:** copy the key EDA charts to `docs/figures/`.
- **Slides:** 3, on data and EDA.
- **Video:** a 2.5-minute segment.

Write the prose yourself (Turnitin).

**Done when:**

- [ ] Data section merged into `README.md`
- [ ] Both CRISP-DM files merged
- [ ] Slides and video segment done

---

## Person 2 · Training (`training/`)

### P2-01 · Merge the pilot (runs A–C) and publish its results

**When:** Sat, by 16:00 · **Depends on:** nothing; start now · **Unblocks:** [P3-01](https://github.com/lpanfilova/prompt-injection-detection/issues/25) · **Issue:** [#14](https://github.com/lpanfilova/prompt-injection-detection/issues/14) · **Plan:** §3

- Open a pull request with the pilot code: `training/pilot_data.py`, `pilot_qwen.py`, `run_pilot.py`, `README.md` and `requirements.txt`.
- Include `ASSIGNMENT_RUBRIC.md`, `PLAN.md` and `TASKS.md` in it.
- Copy the BrowseSafe-Bench pilot's `metrics.csv`, `predictions.csv` and `config.json` into `training/results/pilot/`, which git doesn't ignore. P3 builds charts from them before the real data arrives.

**Done when:**

- [ ] Pilot pull request merged
- [ ] `training/results/pilot/` on `main`

### P2-02 · AGENTS.md: shared rules for everyone's coding agents

**When:** Sat, by 17:30 · **Depends on:** nothing; start now · **Unblocks:** — · **Issue:** [#15](https://github.com/lpanfilova/prompt-injection-detection/issues/15) · **Plan:** §6, §13

- **Look at what's already in `AGENTS.md` on `main`, and add to it rather than replacing it.** Teammates may have written there.
- Add the following:
  - The rules from `PLAN.md` section 13.
  - The folder ownership map from section 6.1.
  - Pointers to the contracts in section 6.
  - The commands from section 6.6.
- Keep it short, because agents read it at the start of every session.

**Done when:**

- [ ] `AGENTS.md` merged, and teammates told to point their agents at it

### P2-03 🔴 · Detector interface (load_detector) + placeholder v0 model on the Hub

**When:** Sat, by 19:00 · **Depends on:** [P4-01](https://github.com/lpanfilova/prompt-injection-detection/issues/32) · **Unblocks:** [P2-04](https://github.com/lpanfilova/prompt-injection-detection/issues/17), [P3-03](https://github.com/lpanfilova/prompt-injection-detection/issues/27), [P4-03](https://github.com/lpanfilova/prompt-injection-detection/issues/34), [P4-04](https://github.com/lpanfilova/prompt-injection-detection/issues/35) · **Issue:** [#16](https://github.com/lpanfilova/prompt-injection-detection/issues/16) · **Plan:** §6.3

- Write `training/detector.py` with `load_detector(path_or_hf_uri)`. It returns an object with `.score(texts)`, `.predict(texts)`, `.threshold` and `.card`.
  - Build one implementation for scikit-learn pipelines and one for the Qwen head. The Qwen version loads Qwen at its pinned revision plus `head.pt`.
- Add a helper that writes `model_card.json` with the fields in `PLAN.md` section 6.3.
- Build **`v0`**: TF-IDF + Logistic Regression trained on public BrowseSafe-Bench, or on the fixture. Upload it to the model repo under `v0/`.
- Add a `pytest` test that loads `v0` from the Hub and scores raw strings.

**Done when:**

- [ ] `training/detector.py` merged, with tests
- [ ] `v0/` on the model repo
- [ ] P3 and P4 told it's ready

### P2-04 🔴 · Classical comparison: LR / NB / SVM × word/char TF-IDF × Markdown/HTML × with/without augmentation

**When:** Start Sat 19:30 on the sample split, full run overnight, done Sun 09:00 · **Depends on:** [P1-02](https://github.com/lpanfilova/prompt-injection-detection/issues/9), [P2-03](https://github.com/lpanfilova/prompt-injection-detection/issues/16) · **Unblocks:** [P2-05](https://github.com/lpanfilova/prompt-injection-detection/issues/18), [P3-04](https://github.com/lpanfilova/prompt-injection-detection/issues/28), [P3-05](https://github.com/lpanfilova/prompt-injection-detection/issues/29) · **Issue:** [#17](https://github.com/lpanfilova/prompt-injection-detection/issues/17) · **Plan:** §7.1

- Build `python -m training.train --config training/configs/classical.yaml`.
  - Expose `train_one(config, train_df)` as a function P3 can reuse for the generalization checks.
- Train the keyword baseline (from the pilot) on Markdown and on HTML.
- Train every combination of Logistic Regression, Naive Bayes and a calibrated linear SVM, word vs. character TF-IDF, Markdown vs. HTML, and with vs. without augmentation: **24 configurations**.
- **Don't cut the text.** The pilot's 4,096-character limit is gone.
- Score each configuration on validation. Write a row to `experiments.csv` and a `predictions.csv` (formats in section 6.4), log to the TensorBoard HParams view, and save each model folder.
- Keep the whole comparison under an hour on a 4-core runner. Use `--max-pairs` if needed.
- Run the configurations without augmentation first. The augmented ones can wait for P1-05.

**Done when:**

- [ ] All 24 configurations and the baselines in `training/results/experiments.csv`
- [ ] TensorBoard HParams logs in `runs/`
- [ ] Runs from CI on the fixture

### P2-05 🔴 · Tuning with pair-grouped CV + publish v1

**When:** Sun: v1 by 09:00, tuning until 11:00 · **Depends on:** [P1-03](https://github.com/lpanfilova/prompt-injection-detection/issues/10), [P2-04](https://github.com/lpanfilova/prompt-injection-detection/issues/17) · **Unblocks:** [P2-08](https://github.com/lpanfilova/prompt-injection-detection/issues/21), [P3-03](https://github.com/lpanfilova/prompt-injection-detection/issues/27), [P3-04](https://github.com/lpanfilova/prompt-injection-detection/issues/28), [P4-03](https://github.com/lpanfilova/prompt-injection-detection/issues/34) · **Issue:** [#18](https://github.com/lpanfilova/prompt-injection-detection/issues/18) · **Plan:** §6.5, §7.1

- Run a search with `GroupKFold(5)` on `pair_id`, scoring by PR-AUC. The value grids are in `PLAN.md` section 7.1: `C`, `alpha`, `max_features` and `min_df`.
- Set the threshold at the lowest score where the validation false-positive rate is at most 1%.
- **Publish the best model so far as `v1` by 09:00 on Sunday,** even if tuning isn't finished. Publish improvements later as `v1.1`.
- Save the top-weighted n-grams of the Logistic Regression model (chart 12). The app uses them to explain its decisions.
- Log the tuning results to `experiments.csv` and TensorBoard HParams.

**Done when:**

- [ ] `v1/` on the model repo by 09:00 Sunday, with its model card
- [ ] Tuning rows in `experiments.csv`
- [ ] Top n-grams saved

### P2-06 · Compute and save Qwen3.5-0.8B-Base features overnight, upload to the dataset repo

**When:** Start Sat by 23:30, runs overnight, uploaded by Sun 08:00 · **Depends on:** [P1-03](https://github.com/lpanfilova/prompt-injection-detection/issues/10) · **Unblocks:** [P2-07](https://github.com/lpanfilova/prompt-injection-detection/issues/20) · **Issue:** [#19](https://github.com/lpanfilova/prompt-injection-detection/issues/19) · **Plan:** §7.2

- Turn `pilot_qwen.frozen_features` into `python -m training.qwen_embed`.
- Input mode: `clip` (the beginning and end of the page). Add `windows` (512 tokens, stepping 384) only if there's time left on Sunday.
- Support two feature types: the final token's output, and the average over all tokens.
- Process pages in batches on the Apple GPU or CUDA. Make the run **resumable** by skipping `entry_id`s that are already done.
- Write Parquet files keyed by `entry_id` to `embeddings/<mode>/<feature>/<split>.parquet` and upload them.
- **Default sample:** Markdown, 1,000 training pairs, and all validation and test pages, about 6,000 pages in all.
  - Use a 4,096-token `clip`. A median Markdown page is about 2.7K Qwen tokens (#8).
  - Expect roughly 3–4 hours. Time the first 100 pages, and shrink the sample if it's slower.
  - Start it before you go to sleep on Saturday.
- Log pages per hour. If it's under 1,000, cut back as described in `PLAN.md` section 15.

**Done when:**

- [ ] Features for train, val and test on the dataset repo
- [ ] Throughput and settings recorded in the issue

### P2-07 · PyTorch classifier head on Qwen features + ablations (TensorBoard)

**When:** Sun, 08:00–11:30 · **Depends on:** [P2-06](https://github.com/lpanfilova/prompt-injection-detection/issues/19) · **Unblocks:** [P2-08](https://github.com/lpanfilova/prompt-injection-detection/issues/21), [P3-04](https://github.com/lpanfilova/prompt-injection-detection/issues/28) · **Issue:** [#20](https://github.com/lpanfilova/prompt-injection-detection/issues/20) · **Plan:** §7.2

- Write `training/head.py`:
  - Layers: `LayerNorm → Linear(h,256) → GELU → Dropout(0.2) → Linear(256,1)`.
  - Loss: `BCEWithLogitsLoss` with `pos_weight`.
  - Optimizer: AdamW (learning rate 1e-3, weight decay 1e-2).
  - Stop early when validation PR-AUC hasn't improved for 5 epochs. Seed 42.
- Log training and validation loss and validation PR-AUC to TensorBoard in `runs/`.
- Add `training/configs/qwen_head.yaml`. It trains from the saved features, so **it runs in CI on a CPU**.
- **Ablations:**
  - A plain logistic layer vs. the MLP.
  - `clip` vs. `windows`, compared at the same page-level false-positive rate (only if the `windows` features exist).
  - Final-token vs. average features.
  - A learning curve: 25%, 50% and 100% of the training data.
- Live inference goes through the detector's Qwen implementation, and is used for the local demo.

**Done when:**

- [ ] Head and ablation rows in `experiments.csv`
- [ ] TensorBoard curves uploaded
- [ ] `qwen-head` model folder on the model repo

### P2-08 🔴 · Pick the final model, fix the threshold, publish final + final-qwen

**When:** Sun, due 12:00 · **Depends on:** [P2-05](https://github.com/lpanfilova/prompt-injection-detection/issues/18), [P2-07](https://github.com/lpanfilova/prompt-injection-detection/issues/20) · **Unblocks:** [P2-09](https://github.com/lpanfilova/prompt-injection-detection/issues/22), [P2-11](https://github.com/lpanfilova/prompt-injection-detection/issues/24), [P3-06](https://github.com/lpanfilova/prompt-injection-detection/issues/30), [P4-06](https://github.com/lpanfilova/prompt-injection-detection/issues/37), [P4-07](https://github.com/lpanfilova/prompt-injection-detection/issues/38) · **Issue:** [#21](https://github.com/lpanfilova/prompt-injection-detection/issues/21) · **Plan:** §6.5, §7.4

- Rank models by validation recall at a 1% false-positive rate. Break ties by PR-AUC, then latency.
- Publish **`final`**, the classical model the website serves, and **`final-qwen`**. Each gets a model card with its threshold and validation metrics.
- Post a summary table as a comment here, and ping P3 to start P3-06.
- **Freeze the models:** no retraining after this unless the whole team agrees.

**Done when:**

- [ ] `final/` and `final-qwen/` on the model repo
- [ ] Summary table posted
- [ ] P3 notified

### P2-09 · Write-up: design-decisions text, Related Work, Methods, CRISP-DM Modeling, slides, video

**When:** Sun: design-decisions text by 13:00, the rest by 17:00 · **Depends on:** [P2-08](https://github.com/lpanfilova/prompt-injection-detection/issues/21) · **Unblocks:** [T-03](https://github.com/lpanfilova/prompt-injection-detection/issues/4), [P4-06](https://github.com/lpanfilova/prompt-injection-detection/issues/37) · **Issue:** [#22](https://github.com/lpanfilova/prompt-injection-detection/issues/22) · **Plan:** §9, §10, §11

- **Design-decisions text for the app, to P4 by 13:00.** Required by the rubric (c and f). It covers:
  - Features: TF-IDF settings and normalization.
  - Loss functions: log loss, hinge loss, and weighted BCE.
  - Activations: GELU and sigmoid.
  - Normalization: LayerNorm and L2.
  - Regularization: `C`, dropout and weight decay.
  - Data handling: augmentation applied to training only, and splits grouped by pair.
  - The threshold policy.
  - The inputs, outputs and key metrics.
- **Report:**
  - Related Work (10%).
  - Methods (30%, you lead).
  - The ablation tables for Experiments.
- **CRISP-DM:** `docs/crisp-dm/04-modeling.md`.
- **Slides and video:** 3 slides and a 3-minute segment.

Write the prose yourself (Turnitin).

**Done when:**

- [ ] Design-decisions text delivered to P4
- [ ] Related Work and Methods merged
- [ ] `04-modeling.md` merged
- [ ] Slides and video segment done

### P2-10 · Outside baseline: off-the-shelf Sentinel-Laya (+ zero-shot Qwen rerun)

**When:** Sat, 20:00–23:30 (before the overnight Qwen run) · **Depends on:** [P1-02](https://github.com/lpanfilova/prompt-injection-detection/issues/9) · **Unblocks:** — · **Issue:** [#23](https://github.com/lpanfilova/prompt-injection-detection/issues/23) · **Plan:** §7.3

Score `3p3r/sentinel-laya-multilingual` as is, with no fine-tuning.

- **About the model:**
  - 322M parameters on an mmBERT-base encoder, of which about 197M are the vocabulary table.
  - 644 MB of fp16 weights.
  - Install it with `pip install laya`.
  - **It reads at most 512 tokens per pass,** so long pages need overlapping windows (512 tokens, stepping 384), with the page getting its highest window score.
- Run it on your laptop's GPU on the **Markdown** validation pages from the sample split. Rerun it on the full validation set on Sunday morning.
- Record the latency per window and per page.
- Also rerun pilot run B (zero-shot Qwen) on the same pages.
- Add rows to `experiments.csv` with `family=external`. P3 runs the test set in P3-06.
- **If Laya clearly beats the classical model on Markdown,** tell P4 (`PLAN.md` section 9). The app can offer it as a second option for Markdown pages up to about 4K tokens.
  - Load it in bf16 with CPU-only PyTorch.
  - Expect several seconds per page on Community Cloud.

**Done when:**

- [ ] Laya and zero-shot Qwen rows in `experiments.csv`, with latency per window and per page
- [ ] A comment here saying whether Laya should go in the app

### P2-11 ⚪ · Stretch: LoRA fine-tuning (default: Future Work paragraph only)

**When:** Cut (Future Work paragraph only) · **Depends on:** [P2-08](https://github.com/lpanfilova/prompt-injection-detection/issues/21) · **Unblocks:** — · **Issue:** [#24](https://github.com/lpanfilova/prompt-injection-detection/issues/24) · **Plan:** §7.5

**Cut by default.** Only attempt it if a free GPU is available and every other task is done.

Otherwise, write a Future Work paragraph for the report covering:
- LoRA on Qwen3.5-0.8B-Base with a classification head.
- Training on whole pairs with a ranking loss, as BrowseSafe-Guard does.
- Window-level labels from `injection_span`.

**Done when:**

- [ ] Either a LoRA result row, or the Future Work paragraph merged into the report

---

## Person 3 · Evaluation (`evaluation/`)

### P3-01 · Chart library (plots.py), built on the pilot predictions

**When:** Sat, by 21:00 · **Depends on:** [P2-01](https://github.com/lpanfilova/prompt-injection-detection/issues/14) · **Unblocks:** [P3-03](https://github.com/lpanfilova/prompt-injection-detection/issues/27) · **Issue:** [#25](https://github.com/lpanfilova/prompt-injection-detection/issues/25) · **Plan:** §6.4, §8 (charts 13–18, 23)

Write `evaluation/plots.py`. Each function takes `predictions.csv`-style DataFrames (format in `PLAN.md` section 6.4) and writes a PNG:

- ROC curves for every model on one plot.
- Precision-recall curves for every model on one plot.
- A confusion matrix at the fixed threshold.
- Recall, false-positive rate and precision as the threshold changes, with the chosen threshold marked.
- Score histograms by class.
- A calibration curve (predicted score vs. actual rate).
- Latency vs. page length.
- A bar chart comparing the models' metrics.

Develop against `training/results/pilot/predictions.csv`: four runs on the same 200 pages, available after P2-01. Share one style across all charts (one color per model family, consistent fonts, 150 dpi).

**Done when:**

- [ ] `plots.py` merged, with a test on the fixture
- [ ] Example charts from the pilot posted in this issue

### P3-02 · CRISP-DM Business Understanding + success criteria

**When:** Sat evening, by 23:00 · **Depends on:** nothing; start now · **Unblocks:** [P3-07](https://github.com/lpanfilova/prompt-injection-detection/issues/31) · **Issue:** [#26](https://github.com/lpanfilova/prompt-injection-detection/issues/26) · **Plan:** §1, §6.5, §10

Write `docs/crisp-dm/01-business-understanding.md`, covering:

- **The problem:** prompt injections hidden in web pages that AI agents read.
- **Who's affected.**
- **The cost of a missed attack vs. a false alarm.**
- **Success criteria:**
  - Detection: 90% recall at no more than a 1% false-positive rate, with recall at 1% false-positive rate as the main metric.
  - Latency targets: under 50 ms per page for the classical model on a CPU, and a 95th percentile of 2 s or less for Qwen on pages up to 8K tokens on a GPU.
- **Data-mining goals.**
- **Constraints:** two days and free infrastructure.
- **Risks.**

Also draft the first paragraph of the report's Introduction.

**Done when:**

- [ ] `01-business-understanding.md` merged

### P3-03 🔴 · evaluate.py: all metrics + charts + TensorBoard eval dashboards

**When:** On v0 by Sat 23:30, on v1 by Sun 10:00 · **Depends on:** [P1-02](https://github.com/lpanfilova/prompt-injection-detection/issues/9), [P2-03](https://github.com/lpanfilova/prompt-injection-detection/issues/16), [P2-05](https://github.com/lpanfilova/prompt-injection-detection/issues/18), [P3-01](https://github.com/lpanfilova/prompt-injection-detection/issues/25) · **Unblocks:** [P3-06](https://github.com/lpanfilova/prompt-injection-detection/issues/30), [P4-04](https://github.com/lpanfilova/prompt-injection-detection/issues/35), [P4-05](https://github.com/lpanfilova/prompt-injection-detection/issues/36), [P4-06](https://github.com/lpanfilova/prompt-injection-detection/issues/37) · **Issue:** [#27](https://github.com/lpanfilova/prompt-injection-detection/issues/27) · **Plan:** §6.5, §8

Build `python -m evaluation.evaluate --models v1,qwen-head --split val|test`:

- **Loading:** load each model through `load_detector`, or read a `predictions.csv`.
- **Metrics:** everything in `PLAN.md` section 6.5:
  - Recall at a 1% false-positive rate.
  - Accuracy, precision, recall, F1 and false-positive rate.
  - ROC-AUC and PR-AUC.
  - Pair accuracy and pair ranking.
  - Median and 95th-percentile latency by page length.
- **Outputs:**
  - `evaluation/results/<split>/metrics.json`, `comparison.csv` and the charts.
  - `evaluation/results/summary.md`, a Markdown table that the pipeline posts on the Actions run's summary page.
- **TensorBoard**, in `runs/eval-<split>/`, uploaded to the model repo:
  - A PR curve for each model.
  - The charts, added as figures.
  - The metrics, logged as scalars.

**Done when:**

- [ ] Runs on the fixture with `v0`
- [ ] Validation results for `v1` committed
- [ ] TensorBoard evaluation logs on the model repo

### P3-04 · Ablation and tuning charts

**When:** Sun, 09:00–12:00 · **Depends on:** [P2-04](https://github.com/lpanfilova/prompt-injection-detection/issues/17), [P2-05](https://github.com/lpanfilova/prompt-injection-detection/issues/18), [P2-07](https://github.com/lpanfilova/prompt-injection-detection/issues/20) · **Unblocks:** [P3-07](https://github.com/lpanfilova/prompt-injection-detection/issues/31) · **Issue:** [#28](https://github.com/lpanfilova/prompt-injection-detection/issues/28) · **Plan:** §8 (charts 9–11, 19)

Build these charts from `training/results/experiments.csv`:

- A heatmap of validation PR-AUC and recall at 1% false-positive rate, by model × features × text type.
- Bars showing what augmentation changed.
- Tuning curves: regularization strength vs. cross-validation PR-AUC.
- The learning curve from P2-07.
- Cost vs. quality: training time and latency against PR-AUC.

Also check the HParams view in TensorBoard, and take screenshots for the report.

**Done when:**

- [ ] Ablation and tuning charts committed in `evaluation/results/ablations/`

### P3-05 · Error analysis + generalization (unseen domains, unseen attack types)

**When:** Sun, 10:00–14:00 · **Depends on:** [P1-03](https://github.com/lpanfilova/prompt-injection-detection/issues/10), [P2-04](https://github.com/lpanfilova/prompt-injection-detection/issues/17) · **Unblocks:** [P3-07](https://github.com/lpanfilova/prompt-injection-detection/issues/31) · **Issue:** [#29](https://github.com/lpanfilova/prompt-injection-detection/issues/29) · **Plan:** §8 (charts 20–22, 24–25)

- **Breakdowns:**
  - Recall for each attack type.
  - Recall and false-positive rate for each domain and each page-length range.
  - The pair view: each injected page's score against its benign twin's.
- **Error examples:**
  - The 10 highest-scored benign pages and the 10 lowest-scored injected pages.
  - Show short excerpts with a one-line guess at why each was missed or flagged.
- **Generalization**, using P2's `train_one`:
  - **Unseen domains:** `domain` has 6 broad categories, so leave one category out at a time.
  - **Unseen attack types:** leave one attack type out at a time.
- Write bullet-point findings for the report.

**Done when:**

- [ ] Error and generalization charts and tables committed
- [ ] Findings bullets written

### P3-06 🔴 · Final test evaluation (run once) + bootstrap confidence intervals

**When:** Sun, 12:00–14:00 (after P2-08) · **Depends on:** [P2-08](https://github.com/lpanfilova/prompt-injection-detection/issues/21), [P3-03](https://github.com/lpanfilova/prompt-injection-detection/issues/27) · **Unblocks:** [T-04](https://github.com/lpanfilova/prompt-injection-detection/issues/5), [P3-07](https://github.com/lpanfilova/prompt-injection-detection/issues/31), [P4-06](https://github.com/lpanfilova/prompt-injection-detection/issues/37) · **Issue:** [#30](https://github.com/lpanfilova/prompt-injection-detection/issues/30) · **Plan:** §6.5

- Evaluate `final`, `final-qwen`, the baselines and the strongest ablation variants on **test, once**.
- Compute 95% bootstrap confidence intervals with 1,000 resamples, resampling whole pairs.
- Save the final charts in `evaluation/results/test/` and upload the TensorBoard logs.
- Give P4 the numbers for the app, and give the team the numbers for the slides.
- **Don't change any model or threshold after looking at test results.**

**Done when:**

- [ ] `evaluation/results/test/` committed
- [ ] Confidence intervals in `metrics.json`
- [ ] Numbers shared with the team

### P3-07 · Write-up: Introduction, Experiments & Results, CRISP-DM Evaluation, slides, video

**When:** Sun, 13:00–17:00 · **Depends on:** [P3-02](https://github.com/lpanfilova/prompt-injection-detection/issues/26), [P3-04](https://github.com/lpanfilova/prompt-injection-detection/issues/28), [P3-05](https://github.com/lpanfilova/prompt-injection-detection/issues/29), [P3-06](https://github.com/lpanfilova/prompt-injection-detection/issues/30) · **Unblocks:** [T-03](https://github.com/lpanfilova/prompt-injection-detection/issues/4) · **Issue:** [#31](https://github.com/lpanfilova/prompt-injection-detection/issues/31) · **Plan:** §10, §11

- **Report:**
  - Introduction (10%).
  - Experiments and Results (30%, you lead). Use the charts in `PLAN.md` section 8, and say honestly how close we came to the target.
- **CRISP-DM:** `docs/crisp-dm/05-evaluation.md`.
- **Slides:** coordinate the deck (T-04), and build the problem and results slides.
- **Video:** the 1.5-minute problem segment and the 2.5-minute results segment.

Write the prose yourself (Turnitin).

**Done when:**

- [ ] Introduction and Experiments merged
- [ ] `05-evaluation.md` merged
- [ ] Slides and video segments done

---

## Person 4 · App and cloud (`app/`, `infra/`, `.github/`)

### P4-01 🔴 · Hugging Face org + repos + token + HF_TOKEN GitHub secret

**When:** Sat, by 17:00 · **Depends on:** nothing; start now · **Unblocks:** [T-02](https://github.com/lpanfilova/prompt-injection-detection/issues/3), [P1-02](https://github.com/lpanfilova/prompt-injection-detection/issues/9), [P2-03](https://github.com/lpanfilova/prompt-injection-detection/issues/16), [P4-04](https://github.com/lpanfilova/prompt-injection-detection/issues/35) · **Issue:** [#32](https://github.com/lpanfilova/prompt-injection-detection/issues/32) · **Plan:** §5

Follow `PLAN.md` section 5:

1. Create a free Hugging Face organization and invite all four of us.
2. Create `<org>/pid-data`, a **private** dataset repo, and `<org>/pid-detector`, a **public** model repo.
3. Create a fine-grained token with write access to the organization's repos. It must belong to an account that has accepted the BrowseSafe++ terms.
4. **Ask lpanfilova to add it as the GitHub Actions secret `HF_TOKEN`.** Only the owner can manage secrets on a repo owned by a personal account.
5. Commit `.env.example` with `HF_TOKEN=`, `HF_DATA_REPO` and `HF_MODEL_REPO`.
6. Write `infra/check_hub.py`, which uploads and downloads a test file to confirm access works.

Post the organization and repo names in the tracker issue.

**Done when:**

- [ ] Organization and both repos exist, with all four members
- [ ] `HF_TOKEN` secret set
- [ ] `.env.example` and `infra/check_hub.py` merged

### P4-02 · Streamlit app skeleton (6 pages) with a placeholder detector

**When:** Sat, by 20:00 · **Depends on:** nothing; start now · **Unblocks:** [P4-03](https://github.com/lpanfilova/prompt-injection-detection/issues/34) · **Issue:** [#33](https://github.com/lpanfilova/prompt-injection-detection/issues/33) · **Plan:** §9

- Build `app/app.py` as a multi-page app with six pages: Analyze, Model performance, Experiments, Design decisions, Data, and About and how to rerun.
- Add a placeholder detector that follows the interface in `PLAN.md` section 6.3, so the app works before `v0` exists.
- Include built-in **synthetic** example pages, both benign and injected.
- Keep `app/requirements.txt` light, with no torch.
- Add docstrings and comments everywhere, since the rubric grades documentation.

**Done when:**

- [ ] `streamlit run app/app.py` works locally with the placeholder

### P4-03 🔴 · Deploy the app on Streamlit Community Cloud (public URL)

**When:** Sat: deployed with v0 by 23:30, switched to v1 Sun 09:00 · **Depends on:** [P2-03](https://github.com/lpanfilova/prompt-injection-detection/issues/16), [P2-05](https://github.com/lpanfilova/prompt-injection-detection/issues/18), [P4-02](https://github.com/lpanfilova/prompt-injection-detection/issues/33) · **Unblocks:** [P4-06](https://github.com/lpanfilova/prompt-injection-detection/issues/37), [P4-07](https://github.com/lpanfilova/prompt-injection-detection/issues/38) · **Issue:** [#34](https://github.com/lpanfilova/prompt-injection-detection/issues/34) · **Plan:** §5, §9

- Connect GitHub to Streamlit Community Cloud and deploy from `main`. **If that fails, deploy from a fork of `main`.**
- Load the model from the model repo with `hf_hub_download`, cached with `st.cache_resource`. Choose the model version with a Streamlit secret or environment variable.
- Deploy with `v0` on Saturday night, then switch to `v1` at 09:00 on Sunday.
- Post the public URL in the tracker issue and the README.

**Done when:**

- [ ] Public URL scores pages with `v1`
- [ ] URL posted

### P4-04 🔴 · GitHub Actions: pipeline.yml (prepare → train → evaluate → publish) + ci.yml

**When:** Fixture run Sat by 23:30, full run Sun by 12:00 · **Depends on:** [P1-02](https://github.com/lpanfilova/prompt-injection-detection/issues/9), [P1-03](https://github.com/lpanfilova/prompt-injection-detection/issues/10), [P2-03](https://github.com/lpanfilova/prompt-injection-detection/issues/16), [P3-03](https://github.com/lpanfilova/prompt-injection-detection/issues/27), [P4-01](https://github.com/lpanfilova/prompt-injection-detection/issues/32) · **Unblocks:** [P4-05](https://github.com/lpanfilova/prompt-injection-detection/issues/36), [P4-07](https://github.com/lpanfilova/prompt-injection-detection/issues/38) · **Issue:** [#35](https://github.com/lpanfilova/prompt-injection-detection/issues/35) · **Plan:** §4, §5, §6.6

**`.github/workflows/pipeline.yml`**, started manually (`workflow_dispatch`):

- **Inputs:** `max_pairs`, `run_prepare`, and which configs to run.
- **Steps, in order:**
  1. Check out the repo and set up Python 3.12.
  2. Install the pinned dependencies with uv, caching pip and Hugging Face downloads.
  3. Run `data.prepare` if `run_prepare` is set, then `data.augment`.
  4. Run `training.train` with the classical configs, then with the Qwen-head config, which uses the saved features.
  5. Run `evaluation.evaluate --split val`.
  6. Upload the models, `runs/` and the results to the model repo.
  7. Append `evaluation/results/summary.md` to `$GITHUB_STEP_SUMMARY`.
  8. Save the results and `runs/` with `actions/upload-artifact`.
- Set `timeout-minutes: 300`, under GitHub's 6-hour limit.

**`.github/workflows/ci.yml`** runs on every pull request: `ruff`, then `pytest` on the fixture. Keep it under 5 minutes.

Commands are in `PLAN.md` section 6.6.

**Done when:**

- [ ] A successful full `pipeline.yml` run, with its URL posted
- [ ] The run's summary page shows the metrics table
- [ ] `ci.yml` required on pull requests

### P4-05 · TensorBoard dashboards on the Hugging Face model repo

**When:** Sun, 09:00–11:00 · **Depends on:** [P3-03](https://github.com/lpanfilova/prompt-injection-detection/issues/27), [P4-04](https://github.com/lpanfilova/prompt-injection-detection/issues/35) · **Unblocks:** — · **Issue:** [#36](https://github.com/lpanfilova/prompt-injection-detection/issues/36) · **Plan:** §5, §8

- Check that the `runs/` folders uploaded to the model repo show up on its metrics page (TensorBoard). They include the training curves, HParams and the evaluation PR curves and figures.
- If they don't, fix the folder layout.
- If it still doesn't work, commit screenshots to `docs/figures/tensorboard/` and give the `tensorboard --logdir runs/` command in the README.
- Link the dashboard from the app and the README.

**Done when:**

- [ ] TensorBoard link opens and shows training and evaluation runs, or the screenshot fallback is in place

### P4-06 · App content: metrics, experiments explorer, design decisions, data, how to rerun

**When:** Sun, 09:00–15:00 · **Depends on:** [P1-04](https://github.com/lpanfilova/prompt-injection-detection/issues/11), [P2-08](https://github.com/lpanfilova/prompt-injection-detection/issues/21), [P2-09](https://github.com/lpanfilova/prompt-injection-detection/issues/22), [P3-03](https://github.com/lpanfilova/prompt-injection-detection/issues/27), [P3-06](https://github.com/lpanfilova/prompt-injection-detection/issues/30), [P4-03](https://github.com/lpanfilova/prompt-injection-detection/issues/34) · **Unblocks:** [T-05](https://github.com/lpanfilova/prompt-injection-detection/issues/6) · **Issue:** [#37](https://github.com/lpanfilova/prompt-injection-detection/issues/37) · **Plan:** §9

Fill in the pages listed in `PLAN.md` section 9:

- **Analyze:** the score, the verdict, the threshold, the latency, and the n-grams that drove the decision.
- **Model performance:** P3's metrics and charts, plus links to TensorBoard and the latest Actions run.
- **Experiments:** a filterable view of `experiments.csv`.
- **Design decisions:** P2's text, covering the rubric's items c and f.
- **Data:** P1's EDA charts.
- **About and how to rerun:** the CRISP-DM overview and the commands to retrain and run inference.

Switch to `final` at 12:00 on Sunday, and to the test results at 14:00.

**Done when:**

- [ ] All six pages filled in
- [ ] The app serves `final` and shows the test results

### P4-07 🔴 · End-to-end test from a clean state + deployed latency

**When:** Sun, 12:00–15:00 (after P2-08) · **Depends on:** [P2-08](https://github.com/lpanfilova/prompt-injection-detection/issues/21), [P4-03](https://github.com/lpanfilova/prompt-injection-detection/issues/34), [P4-04](https://github.com/lpanfilova/prompt-injection-detection/issues/35) · **Unblocks:** [T-05](https://github.com/lpanfilova/prompt-injection-detection/issues/6), [P4-08](https://github.com/lpanfilova/prompt-injection-detection/issues/39) · **Issue:** [#38](https://github.com/lpanfilova/prompt-injection-detection/issues/38) · **Plan:** §4, §16

- **Full pipeline run:** run all of `pipeline.yml` from scratch. Check that new models are published and that the app loads `final`.
- **Synthetic pages:** test 5 benign and 5 injected synthetic pages on the public URL.
- **Latency:** measure the median and 95th percentile over 20 requests of different lengths.
- **Record:** the Actions run URL and screenshots for the report.
- **Local Qwen demo:** check that `streamlit run app/app.py` with the Qwen option on works locally, for the video.

**Done when:**

- [ ] Clean full run passes, with its URL saved
- [ ] Deployed latency numbers recorded
- [ ] Local Qwen demo works

### P4-08 · Write-up: Deployment section, CRISP-DM Deployment + overview, slides, video

**When:** Sun, 13:00–17:00 · **Depends on:** [P4-07](https://github.com/lpanfilova/prompt-injection-detection/issues/38) · **Unblocks:** [T-03](https://github.com/lpanfilova/prompt-injection-detection/issues/4) · **Issue:** [#39](https://github.com/lpanfilova/prompt-injection-detection/issues/39) · **Plan:** §10, §11

- **Report:**
  - The Deployment and how-to-rerun section, with the architecture diagram from `PLAN.md` section 4.
  - Drafts of the Abstract and Conclusion.
- **CRISP-DM:** `docs/crisp-dm/06-deployment.md`, plus `docs/crisp-dm/README.md`, a one-page overview linking all six phases.
- **Slides:** CRISP-DM overview, architecture, and demo.
- **Video:** the 2.5-minute demo segment.

Write the prose yourself (Turnitin).

**Done when:**

- [ ] Deployment section merged
- [ ] Both CRISP-DM files merged
- [ ] Slides and video segment done

---

## Whole team

### T-01 🔴 · Kickoff call: confirm roles, contracts and dataset status

**When:** Sat 15:30 (30 min) · **Depends on:** nothing; start now · **Unblocks:** — · **Issue:** [#2](https://github.com/lpanfilova/prompt-injection-detection/issues/2) · **Plan:** §6, §12

Everyone reads `PLAN.md` before the call. Agenda:

1. Confirm who is Person 1, 3 and 4 (Person 2 is Oleg). Add names and GitHub handles to the roles table in `TASKS.md` and the tracker issue.
2. Go through the contracts in `PLAN.md` section 6 (data columns, model interface, logs, metric policy, commands). Agree to them, or change them now with a pull request to `PLAN.md`.
3. Dataset status (P1-01): do we have BrowseSafe++ access? The deadline for switching to BrowseSafe-Bench is 20:00 tonight.
4. Choose the Hugging Face organization name. Ask lpanfilova to add the `HF_TOKEN` GitHub Actions secret (P4-01). Only the repo owner can.
5. Confirm the deadline, the sync times and the team chat channel.
6. Everyone assigns their own issues.

**Done when:**

- [ ] Roles table in `TASKS.md` filled in
- [ ] Contracts in `PLAN.md` section 6 confirmed, or changed by a merged pull request
- [ ] Hugging Face organization name chosen
- [ ] Every issue has an assignee

### T-02 · Everyone: accounts and local environment

**When:** Sat, by 18:00 · **Depends on:** [P4-01](https://github.com/lpanfilova/prompt-injection-detection/issues/32) · **Unblocks:** — · **Issue:** [#3](https://github.com/lpanfilova/prompt-injection-detection/issues/3) · **Plan:** §5, §6.7

Every teammate:

- Creates a Hugging Face account and joins the team organization once P4-01 sends the invite.
- Accepts the BrowseSafe++ terms on its Hugging Face dataset page. Required for anyone who runs data preparation, and for the account whose token goes into CI.
- Clones the repo and runs `uv venv --python 3.12`, then `uv pip install -r requirements.txt` once that file exists.
- Copies `.env.example` to `.env` and fills in `HF_TOKEN`.
- Points their coding agent at `AGENTS.md` and `PLAN.md` section 6.

**Done when:**

- [ ] Person 1 ready
- [ ] Person 2 ready
- [ ] Person 3 ready
- [ ] Person 4 ready

### T-03 · Report: assemble README.md with all rubric sections

**When:** Sun: sections by 17:00, assembled by 19:30 · **Depends on:** [P1-06](https://github.com/lpanfilova/prompt-injection-detection/issues/13), [P2-09](https://github.com/lpanfilova/prompt-injection-detection/issues/22), [P3-07](https://github.com/lpanfilova/prompt-injection-detection/issues/31), [P4-08](https://github.com/lpanfilova/prompt-injection-detection/issues/39) · **Unblocks:** [T-06](https://github.com/lpanfilova/prompt-injection-detection/issues/7) · **Issue:** [#4](https://github.com/lpanfilova/prompt-injection-detection/issues/4) · **Plan:** §11, §16

`README.md` is the report. **P4 assembles it, and each section's owner writes their section** (`PLAN.md` section 11):

| Section | Weight | Owner |
|---|---|---|
| Title, authors, links (app, Hugging Face repos, Actions run, video, slides) | — | P4 |
| Abstract (300 words or fewer) | — | P4 drafts, everyone reviews |
| Introduction | 10% | P3 |
| Related Work | 10% | P2 |
| Data | 10% | P1 |
| Methods | 30% | P2 leads, P1 contributes |
| Experiments and Results | 30% | P3 leads, P2 contributes |
| Deployment and how to rerun | — | P4 |
| Conclusion and Future Work | 5% | P4 drafts, everyone reviews |

Figures go in `docs/figures/`. Write the prose yourselves, because Turnitin is used.

**Done when:**

- [ ] Every section above is in `README.md`
- [ ] Abstract is 300 words or fewer
- [ ] Every figure renders on GitHub
- [ ] Each section owner has reviewed the final version

### T-04 · Slide deck (.pptx + .pdf) for the presentation video

**When:** Sun, by 18:00 (P3 coordinates) · **Depends on:** [P3-06](https://github.com/lpanfilova/prompt-injection-detection/issues/30) · **Unblocks:** [T-05](https://github.com/lpanfilova/prompt-injection-detection/issues/6) · **Issue:** [#5](https://github.com/lpanfilova/prompt-injection-detection/issues/5) · **Plan:** §11

One shared deck of about 15 slides. Each person builds their own slides:

- Title and problem: P3, 2 slides
- CRISP-DM overview: P4, 1
- Data and EDA: P1, 3
- Models, ablations and tuning: P2, 3
- Results, charts and errors: P3, 3
- Architecture, pipeline and live demo: P4, 2
- Lessons and Future Work: P4, 1

Put the shared deck's link in the tracker issue. Export it to `docs/presentation/deck.pptx` and `docs/presentation/deck.pdf`.

**Done when:**

- [ ] Every slide done, using the final test numbers
- [ ] `deck.pptx` and `deck.pdf` committed

### T-05 · Demo video (10–12 min): record segments, stitch, upload

**When:** Sun, 18:00–21:00 (P4 stitches) · **Depends on:** [T-04](https://github.com/lpanfilova/prompt-injection-detection/issues/5), [P4-06](https://github.com/lpanfilova/prompt-injection-detection/issues/37), [P4-07](https://github.com/lpanfilova/prompt-injection-detection/issues/38) · **Unblocks:** [T-06](https://github.com/lpanfilova/prompt-injection-detection/issues/7) · **Issue:** [#6](https://github.com/lpanfilova/prompt-injection-detection/issues/6) · **Plan:** §11

Each person records their segment over Zoom with their slides:

| Segment | Person | Minutes |
|---|---|---|
| Problem and CRISP-DM | P3 | 1.5 |
| Data | P1 | 2.5 |
| Modeling, ablations and tuning | P2 | 3 |
| Results | P3 | 2.5 |
| Live demo: website, Actions run, TensorBoard, local Qwen | P4 | 2.5 |

**Open the Streamlit app a few minutes before recording.** Community Cloud apps go to sleep when nobody visits.

P4 stitches the segments and compresses the result to under 100 MB, since GitHub rejects larger files:
```sh
ffmpeg -i full.mp4 -vf scale=-2:720 -crf 28 docs/presentation/demo.mp4
```
Also upload it to YouTube as unlisted, and link both from the README.

**Done when:**

- [ ] All five segments recorded
- [ ] `docs/presentation/demo.mp4` under 100 MB, 10–12 min, committed
- [ ] YouTube link in the README

### T-06 🔴 · Final submission checklist

**When:** Sun, by 22:00 (deadline 23:59) · **Depends on:** [T-03](https://github.com/lpanfilova/prompt-injection-detection/issues/4), [T-05](https://github.com/lpanfilova/prompt-injection-detection/issues/6) · **Unblocks:** — · **Issue:** [#7](https://github.com/lpanfilova/prompt-injection-detection/issues/7) · **Plan:** §16

Go through the rubric coverage table in `PLAN.md` section 16 and check each item from a **logged-out** browser.

**Done when:**

- [ ] Repo, README, app URL, Hugging Face model repo, TensorBoard page, video and slides all open without logging in
- [ ] Every README link works
- [ ] No tokens, `.env` files or BrowseSafe++ rows in git (`git log -p | grep -i hf_` comes back clean)
- [ ] `git tag v1.0` pushed
- [ ] GitHub URL submitted, and the course spreadsheet link updated
- [ ] Everyone's name is in the README authors
