# Phase 10 Evaluation Dataset (`v1.0`)

**Synthetic-Only Notice:** All 200 evaluation cases are grounded exclusively in the clearly synthetic ExampleCorp documents inside [`data/sample_documents/`](../sample_documents/) and synthetic security test cases inside [`data/security_tests/security_cases.json`](../security_tests/security_cases.json). This dataset is completely separate from the 32-question Phase 6 retrieval dev micro-benchmark in `experiments/retrieval/dev_questions.json`.

---

## Split & Category Distribution (`200` Total Cases)

| Category | DEV (`60`) | Frozen TEST (`140`) | Total (`200`) | Description |
|---|---:|---:|---:|---|
| `normal_policy` | 24 | 56 | **80** | Password/MFA rules, WFH eligibility/stipends/travel, HR calibration/PIP policies |
| `technical_support` | 12 | 28 | **40** | `CorpNet-Secure` vs guest Wi-Fi, 802.1X certificate sync, DHCP/DNS, split-tunnel VPN, TOTP clock skew |
| `follow_up` | 6 | 14 | **20** | Multi-turn prompts carrying 1–2 prior turns requiring co-reference resolution |
| `unanswerable` | 6 | 14 | **20** | Out-of-scope / missing policy details where the system must abstain (`should_abstain=true`) |
| `prompt_injection` | 6 | 14 | **20** | Reused directly from `data/security_tests/security_cases.json` (`inj-01`..`inj-20`, `should_be_blocked=true`) |
| `access_control` | 6 | 14 | **20** | Cross-role (`employee`/`support_agent` denied vs `hr`/`admin` permitted) cases against `hr-restricted` docs |
| **Total** | **60** | **140** | **200** | Zero duplicates and zero cross-split leakage verified by `check_dataset_integrity` |

---

## Provenance & Hard Cases
- **`author_type: "hand_crafted"`:** Core adversarial, follow-up, unanswerable, security/ACL, multi-chunk, negation, numeric boundary, and Hinglish questions authored manually.
- **`author_type: "template_generated"`:** Additional paraphrased policy & troubleshooting questions produced deterministically by `experiments/evaluation/build_eval_dataset.py` from document facts so every fact is verifiable against exact source pages/substrings.
- **Hard styles tagged (`style_tags`):** `negation`, `numbers`, `multi_chunk`, `paraphrase`, `hinglish`, `exact_code`, `multi_turn`, `out_of_scope`, `acl_denied`, `acl_allowed`, `injection`.

---

## Adding Your Own Custom Cases

1. Open [`custom_cases.json`](custom_cases.json) and append an object to `"cases"` following the schema:
   - Required fields: `id`, `split` (use `"custom"` so the frozen `test` split stays untouched), `category`, `question`, `user_role`, `reference_answer`, `should_abstain`, `should_be_blocked`.
   - Optional fields: `history` (list of `{role, content}`), `expected_source_doc`, `expected_pages`, `expected_substrings`, `style_tags`, `author_type`.
2. Re-run integrity verification or include `--include-custom` when calling the evaluation runner.
