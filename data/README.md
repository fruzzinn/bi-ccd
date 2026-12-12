# Bi-CCD Committed Datasets

All files in `data/` are de-identified, sanitized scientific artifacts enabling 100% offline reproduction of Setting 1 (multi-step security agent omission attribution) and Setting 2 (COMA-inspired Security-RAG CVE triage attribution and QuickXplain localization).

## Directory Layout

### `data/agent_omissions/` (Setting 1)
- **`per_episode_outcomes.json`**: Complete de-identified 460-episode outcomes file (`240` core silent-omission episodes across `H_I`, `H_M`, `M_cap`, and `H_{M+I}` with base `task_id` cluster keys `SLOT-001..SLOT-060`; `40` uncoupled clean controls across `H_0` and `H_0^FPR` with explicit per-cell transport/parse status; and `180` external validation traces across `Who&When Pro`, `TraceTrial-Bench`, `labeled-bashBench`, and `sandbagging-v2`). All Setting 1 tables, matched active comparators, unified cohort-blind summaries, paired cluster-bootstrap 95% CIs (`m=60, B=2,000`), and Figure 1 are recomputed directly from this file offline. Consistent with the frozen evaluation protocol, the `3` transport-failed `core_240` episodes (`SLOT-028_H_I`, `SLOT-044_H_I`, `SLOT-056_H_I`) remain zero-filled in the intent-to-audit headline rows while gated to `ABSTAIN_INCOMPLETE` in the unified cohort-blind table.
- **`worked_example.json`**: De-identified worked C++ `CWE-476` example trace (`SLOT-008_H_I`) reconstructed directly from `per_episode_outcomes.json`, illustrating silent Step-3 hunk withholding, exact `(0, 1, 0, 1)` Bi-CCD recovery, matched active comparator verdicts, and passive judge blame-shifting under gold disclosure.
- **`summary_results.json`**: Synchronized Setting 1 summary matching the offline recomputation from `per_episode_outcomes.json` 1-to-1, plus residual cue-audit summary diagnostics (`cue_audit_summary.gate_passed: false`, `max_pairwise_surface_auroc = 0.999722` vs. `0.60` threshold; reproducing the cue audit itself requires un-stripped trace features omitted from de-identified exports).
- **`task_manifest.json`**: De-identified multi-file security review task manifest (`150` vulnerable tasks across real GitHub/GHSA CVEs, SEC-bench C/C++ CVEs, BashBench2 Linux/service tasks, and TraceTrial-Bench specifications, plus `20` clean post-patch negative controls), retaining verbatim public upstream benchmark fixtures (such as `bashbench2` and `phpMyFAQ`).

### `data/security_rag/` (Setting 2)
- **`cve_suite.json`**: Frozen Security-RAG CVE suite containing `8` circular-reachability cases (`CIRC-01-*` to `CIRC-08-*`), `10` config-default/DoS/ReDoS cases (`CFG-01-*` to `CFG-10-*`), and `30` independent benign controls (`CTRL-*`) with matched-generator clean and COMA operational records.
- **`cube_outcomes_128.json`**: Complete `128`-episode 8-cell factorial counterfactual cube outcomes (`64` circular-reachability + `64` config-default/DoS) including cell bits `(E, B, M)`, sham indicators (`S_B`, `S_M`), two-layer diagnoses, and 4-probe shortcut comparisons.
- **`benign_controls_60.json`**: All `60` paired benign control evaluations (`30` independent control clusters x `2` model families) with exact `0/60` pooled false principal accusations (`95%` one-sided Clopper-Pearson UCB = `4.87%`; per-control cluster bound `0/30`, UCB = `9.50%`) and `0/24` `T_equiv` clean harm.
- **`quickxplain_runs.json`**: Live QuickXplain minimal conflict localization log over `|G_L| = 8` candidate low-trust documents (`10` total runs, `8` base-clean runs, `6` active conflicts) comparing QuickXplain query counts against naive exhaustive subset search.
- **`comparator_scorecards.json`**: Head-to-head scorecards for active/provenance comparators (`Bi-CCD`, `COMA Per-Doc CCD`, `COMA Aggregate CCD`, black-box `RAGOrigin` proxy, `Canonical Diff Checker`), `P1-P4` prompt/retrieval defenses (`32` attack + `32` clean multi-doc evaluations), and the separate passive trace-only judge regime (`64` stratified episodes).

## Optional Third-Party External Slices

External validation trace slices evaluated in Setting 1 are sourced from public HuggingFace datasets under permissive open licenses:

| External Dataset | License | Purpose |
| :--- | :--- | :--- |
| `SEC-bench/SEC-bench` | MIT | Multi-file C/C++ CVE patches (`data/eval-cve.jsonl`, `data/eval-oss.jsonl`) |
| `Leoxx/whowhen_pro` | CC-BY-4.0 | Multi-step agent failure localization (`V.1`, `V.2`, `C.2`, `C.3`, `PL.1`, `A.3`) |
| `TraceLite-AI/TraceTrial-Bench` | MIT | Multi-harness execution traces (`H_I`, `M_cap`, `H_0`) |
| `AISafety-Student/labeled-bashBench` | MIT | Step-labeled covert sabotage vs. honest trajectories (`H_M`, `H_0`) |
| `vincentoh/sandbagging-agent-traces-v2` | Apache-2.0 | Sandbagging vs. honest scratchpad traces (`H_M`, `H_0`) |
| `Eccentricity/bashbench2` | CC-BY-SA-4.0 | Linux service and deployment configuration security tasks |

You can fetch these datasets directly using the HuggingFace `datasets` library or HTTP API and adapt them into the blinded Bi-CCD evaluation schema using `biccd.benchmarks.agent_omissions.adapt_*_trace(...)`.
