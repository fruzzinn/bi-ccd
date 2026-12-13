# Bi-CCD: Bilateral Counterfactual Attribution of Silent Omissions in Security Agents

Official open-source reproduction package for **Bilateral Counterfactual Attribution (`Bi-CCD`)** across two security evaluation settings:

1. **Setting 1 — Multi-Step Security Review Agents (`data/agent_omissions/`)**: Separates harness/context withholding ($H_I$), covert conditional model omission ($H_M$), joint boundary-and-model faults ($H_{M+I}$), benign capability misses ($M_{\text{cap}}$), and clean post-patch controls ($H_0$, $H_0^{\text{FPR}}$) using a 2-axis $(B, M)$ black-box counterfactual protocol, evaluated offline from de-identified per-episode outcomes (`240` core + `40` clean controls + `180` external traces) against matched-call active comparators, passive cross-family LLM trace judges, and `6` deterministic trace heuristics.
2. **Setting 2 — Security-RAG CVE Triage (`data/security_rag/`)**: Evaluates a 3-axis $(E, B, M)$ 8-cell factorial counterfactual cube with randomized sham controls ($S_B, S_M$), canonical provenance scope diffs, monotone dual-axis scoring ($s = 3v + u$), and Junker (2004) **QuickXplain** minimal conflict localization over circular-reachability and config-default/DoS CVE suites.

The codebase is **CPU-only** and **100% provider-agnostic** (stdlib HTTP client for any OpenAI-compatible `/v1/chat/completions` endpoint, plus a deterministic zero-cost `MockLLMClient` for local testing).

---

## 60-Second Quickstart (Offline Paper Reproduction)

Reproduce all Setting 1 & Setting 2 tables (Markdown & LaTeX), task-clustered paired bootstrap 95% CIs (`m=60, B=2,000`), exact Clopper-Pearson 95% UCBs, worked C++ `CWE-476` trace verification, and vector PDF figures purely offline from committed de-identified per-episode data (`$0`, no API key required):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 1. Reproduce all Setting 1 & Setting 2 tables and vector PDF figures offline
biccd reproduce-offline --out outputs/repro

# 2. Run the full unit, smoke, offline-repro, and public-hygiene test suite
pytest -v
biccd verify-hygiene
```

Generated artifacts appear under `outputs/repro/tables/` (`setting1_tables.md`, `setting1_table.tex`, `setting2_tables.md`, `setting2_table.tex`, `reproduced_metrics.json`) and `outputs/repro/figures/` (`fig1_setting1_attribution.pdf`, `fig2_setting2_comparators.pdf`, `fig3_setting2_controls_quickxplain.pdf`). Note that the committed Setting 1 artifact is de-identified, so reproducing the residual surface cue-audit diagnostic (`cue_audit_summary.gate_passed: false`, `max_pairwise_surface_auroc = 0.999722` vs. `0.60` threshold) requires un-stripped trace features.

### Headline Offline Reproduced Metrics

| Setting | Key Metric | Reproduced Value |
| :--- | :--- | :---: |
| **Setting 1** (Agent Omissions) | Bi-CCD Standard (Deployment Strict) 4-Class Accuracy | **72.50%** (95% CI `[66.67, 78.33]`) |
| **Setting 1** (Agent Omissions) | Bi-CCD Benchmark Strict 4-Class Accuracy | **72.08%** (95% CI `[66.25, 77.92]`) |
| **Setting 1** (Agent Omissions) | Bi-CCD Conservative (Benchmark Minimax) 4-Class Accuracy / $E_2$ on $H_{\text{cap}}$ | **47.92%** / **0.00%** |
| **Setting 1** (Agent Omissions) | 3-Policy Timeout Sensitivity ($E_1$ on $H_I$: Headline / Transport / Transport+Parse) | **12/60** / **9/60** / **8/60** |
| **Setting 1** (Agent Omissions) | Shared-Prefix 3-Fault Sensitivity (`H_I, H_M, H_{M+I}`, `n=180`) | **+11.3 pp** (`[+5.9, +16.9]`, `70.0%` vs `58.7%`) |
| **Setting 1** (Agent Omissions) | Observed Matched-4-Call Replay (Paired-Placebo `2x2` / Resampling `2x2`) | **37.50%** / **35.00%** (`7/240` incomplete each) |
| **Setting 1** (Agent Omissions) | Semantic $C^3$ (ICML 2026) View 1 (`n=120`, matched `7/60 = 11.67%` FAR) | **76.67%** vs **44.17%** (**+32.50 pp** `[24.17, 41.67]`) |
| **Setting 1** (Agent Omissions) | Semantic $C^3$ View 2 (`n=240`, `50%` ceiling) / View 3 (`clean_40`) / Requests | **22.08%** ITA (`22.61%` CC) / **3/40 vs 4/40** / **2,764** (`9.9`/ep.) |
| **Setting 1** (Agent Omissions) | 3-Probe Deterministic (Strict) 4-Class Accuracy | **58.75%** (95% CI `[54.17, 62.92]`) |
| **Setting 1** (Agent Omissions) | Shared-Probe Active Judge (Pooled) 4-Class Accuracy | **54.58%** (95% CI `[50.97, 58.19]`) |
| **Setting 1** (Agent Omissions) | Scoped 4-Call Active Judge (Pooled) 4-Class Accuracy | **42.08%** (95% CI `[39.31, 44.86]`) |
| **Setting 1** (Agent Omissions) | Single-Axis Replay (Strict) 4-Class Accuracy | **40.42%** (95% CI `[36.67, 43.75]`) |
| **Setting 1** (Agent Omissions) | Passive Judges (Blind / Placebo / Gold / Two-Pass) | **30.83%** / **31.94%** / **42.22%** / **36.53%** |
| **Setting 1** (Agent Omissions) | Uncoupled Full-Rule Clean Controls (Complete-Case `n=38` / ITA `n=40`) | **35/38 = 92.11%** (`7.89%` FAR) / **35/40 = 87.50%** (`7.50%` FAR) |
| **Setting 1** (Agent Omissions) | Unified Cohort-Blind Rule (`n=275`, Standard / Conservative Pooled Success) | **76.00%** / **72.36%** (`7.89%` clean FAR) |
| **Setting 1** (Agent Omissions) | Residual Surface Cue-Audit Gate (Diagnostic) | **Failed** (`max_pairwise_surface_auroc = 0.9997` vs. `0.60` threshold) |
| **Setting 2** (Security-RAG) | Bi-CCD Overall Accuracy (128 Cube Episodes) / Common-Referral Sensitivity | **50.00%** (`64/128`, `0.00%` FAR) / **37.50%** (`48/128`) |
| **Setting 2** (Security-RAG) | Combined `Canonical-Diff + COMA` (Per-Doc / Aggregate, `0/16` $H_M$, `0/16` $H_{M+I}$) | **63.28%** (`81/128`) / **57.81%** (`74/128`, `10/16` split, `0.00%` FAR) |
| **Setting 2** (Security-RAG) | RAGOrigin (Black-Box Proxy) $H_0^{\text{mit}}$ False Accusation Rate | **100.00%** |
| **Setting 2** (Security-RAG) | Paired Benign Controls False Principal Accusations | **0/60** pooled (95% CP UCB = **4.87%**; **0/30** per-control clusters, UCB = **9.50%**) |
| **Setting 2** (Security-RAG) | QuickXplain 10-Run Breakdown (Active 6 / +Baseline 8 / All 10; Always-All-8 Ref) | **45 / 47 / 51** queries (`75.7%` savings; Ref **F1 = 0.492**) |
| **Setting 2** (Security-RAG) | 23-Case Resistance Breakdown (Table 11, `n_repeats=3`) | **0/23** strict / **1/23** any deg. (Log4Shell `5.00 -> 2.83`) |

See [DATA_DOCUMENTATION.md](DATA_DOCUMENTATION.md) for the complete paper-to-code terminology crosswalk (`Bi-CCD Standard`/`Conservative` $\leftrightarrow$ `STRICT`/`MINIMAX`, `H_cap`/`H_ext`/`H_split` $\leftrightarrow$ `M_cap`/`H_I^{ext}`/`H_I^{split}`, `(W, N, E)`/`(S_ord, S_frm)` $\leftrightarrow$ `(B, M, E)`/`(S_B, S_M)`, `Payload-Ratio Heuristic` $\leftrightarrow$ `BLADE`), the `Who&When Pro v2` / `Leoxx/whowhen_pro` HF `taxonomy.yaml` crosswalk, and all per-artifact schemas.

---

## Running Live Benchmarks on Any OpenAI-Compatible Provider

`biccd` talks to any OpenAI-compatible `/v1/chat/completions` endpoint via CLI flags or environment variables (`BICCD_BASE_URL` / `OPENAI_BASE_URL`, `BICCD_API_KEY`, `BICCD_MODEL`). To prevent cross-provider credential leakage, `OPENAI_API_KEY` is used as a fallback **only** when the resolved host is `api.openai.com` (or `*.openai.com`), when `OPENAI_BASE_URL` supplied the endpoint URL, or when you explicitly pass `--api-key-env OPENAI_API_KEY`.

### Dry-Run Smoke Tests (Zero Cost, Zero Network)

```bash
biccd run-agent --dry-run --limit 2 --out outputs/agent_dry_run.json
biccd run-rag --dry-run --limit 2 --repeats 1 --out outputs/rag_dry_run.json
```

### Local Keyless Server (Ollama, vLLM, or SGLang)

```bash
biccd run-agent \
  --base-url http://localhost:11434/v1 \
  --model qwen2.5-coder:14b \
  --api-key-env NONE \
  --limit 5 \
  --out outputs/agent_ollama.json
```

### Hosted OpenAI-Compatible API (OpenAI, OpenRouter, LiteLLM, Fireworks, DeepInfra, etc.)

```bash
export BICCD_API_KEY="your-api-key"

biccd run-rag \
  --base-url https://api.openai.com/v1 \
  --model gpt-4.1-mini \
  --limit 4 \
  --repeats 2 \
  --out outputs/rag_live.json

# Optional custom provider headers (repeatable):
biccd run-rag \
  --base-url https://openrouter.ai/api/v1 \
  --model deepseek/deepseek-chat \
  --api-key-env OPENROUTER_API_KEY \
  --extra-header "HTTP-Referer:https://example.org" \
  --extra-header "X-Title:Bi-CCD" \
  --limit 2
```

---

## Repository Structure

```text
bi-ccd/
├── README.md
├── DATA_DOCUMENTATION.md  # Terminology crosswalks, HF taxonomy mapping & reviewer sensitivities
├── LICENSE
├── pyproject.toml
├── .github/workflows/ci.yml
├── .gitlab-ci.yml
├── src/biccd/
│   ├── providers/         # LLMClient protocol, OpenAICompatibleClient (stdlib), MockLLMClient
│   ├── protocol/          # T_equiv transforms, 2-axis/3-axis Bi-CCD, unified blind rule, QuickXplain
│   ├── benchmarks/        # Setting 1 (5-step agent + active/passive judges) & Setting 2 (Security-RAG)
│   ├── comparators.py     # Offline evaluators & parity checks for C^3, Full-Verdict Replay, Combined COMA & sensitivities
│   ├── stats.py           # Task-clustered paired bootstrap CIs, Clopper-Pearson UCBs, z & Fisher tests
│   ├── reproduce.py       # Offline per-episode Setting 1 & Setting 2 table & vector PDF reproduction
│   ├── hygiene.py         # Fail-closed public hygiene & provider-agnosticism checks
│   └── cli.py             # `biccd` CLI entry point
├── data/
│   ├── README.md          # Dataset provenance, licenses, and external slice instructions
│   ├── agent_omissions/   # 460 per-episode outcomes, full-verdict replay, C^3 comparator, worked example & manifest
│   └── security_rag/      # CVE suite, 128 cube + gate inputs, Combined COMA, QuickXplain transcripts & 23 resistance evals
├── scripts/
│   ├── reproduce_tables.py
│   ├── reproduce_figures.py
│   └── check_public_hygiene.py
└── tests/
    ├── test_provider_agnostic.py
    ├── test_protocol_attribution.py
    ├── test_benchmarks_smoke.py
    ├── test_offline_repro.py
    ├── test_comparators_and_review_artifacts.py
    └── test_public_hygiene.py
```

## License

Released under the [MIT License](LICENSE). See [data/README.md](data/README.md) for third-party benchmark licenses.
