# Chapter 7: Experimental Setup

## 7.1 Synthetic Knowledge Corpus (`data/sample_documents/`)

To guarantee zero private or proprietary corporate data, four representative multi-page synthetic policy documents were generated (`generate_samples.py`):

| Filename | Format | Department | Access Level | Content Focus |
|---|---|---|---|---|
| `it_password_and_mfa_policy.pdf` | PDF | `it` | `public` | 14-char passwords, 5-attempt lockout, FIDO2/TOTP MFA, privileged JIT rules |
| `wifi_and_vpn_troubleshooting.txt` | TXT | `it` | `public` | `CorpNet-Secure` 802.1X EAP-TLS, `ipconfig /flushdns`, `CorpVPN` clock skew, `nslookup` |
| `remote_work_and_wfh_policy.docx` | DOCX | `hr` | `internal` | 3-day hybrid rule, 10 AM–4 PM core hours, `600 USD` stipend, 15-day remote travel |
| `hr_compensation_and_disciplinary_guidelines.pdf` | PDF | `hr` | `hr-restricted` | 3%–12% compensation bands, 45-day PIP, dual-approval disciplinary termination |

## 7.2 Synthetic Ticket Dataset (`data/ticket_dataset/tickets.csv`)

- **Size & Schema:** `1,400` synthetic rows with columns `text`, `category` (8 classes), `priority` (4 classes), and `team`.
- **Realism Controls:** Varied templates, abbreviations, typos, short messages, Hinglish phrasing, overlapping cross-domain symptoms, and ~4% intentional label noise (fixed seed `42`).
- **Splits:** Stratified `70%` train (`980`), `15%` validation (`210`), `15%` held-out test (`210`), verified for **zero text leakage** across splits.

## 7.3 Evaluation Benchmark Dataset (`data/evaluation_dataset/`)

| Split | Cases | Composition & Provenance |
|---|---:|---|
| **Base DEV** | `60` | `24` normal policy, `12` technical support, `6` follow-up, `6` unanswerable, `6` prompt injection, `6` access control |
| **Custom DEV** | `20` | Hand-written hard DEV cases (negation, numbers, multi-chunk, Hinglish, ACL, injection) in `custom_cases.json` |
| **Frozen TEST** | `140` | `56` normal policy, `28` technical support, `14` follow-up, `14` unanswerable, `14` prompt injection, `14` access control |

Leakage verification (`test_eval_dataset_schema_quotas_and_no_leakage`) confirmed zero duplicate IDs, zero duplicate questions within splits, and zero dev/test leakage.

## 7.4 Experimental Protocol

1. **Retrieval & Prompt Sweeps (DEV only):** Experiments `a–e` ran strictly on DEV inside isolated `eval_exp` Postgres tables (`a`: retrieval/FTS modes; `b`: chunk size/overlap; `c`: `all-MiniLM-L6-v2` vs `BAAI/bge-small-en-v1.5`; `d`: 3 prompt variants with Ragas on Groq; `e`: abstention thresholds across all `80` DEV queries).
2. **Frozen TEST Protocol:** Configuration locked in `experiments/evaluation/selected_config.json`, then executed **once** on the `140` frozen TEST cases (`openai/gpt-oss-20b` generator; `openai/gpt-oss-120b` Ragas judge on a `12`-case stratified sample; disk cache resume under `data/evaluation_dataset/.eval_cache` across Groq quota windows).
3. **Security & Test Environment:** All automated CI and unit/security checks used deterministic `FakeLLM` alongside real PostgreSQL ACL queries (`60 passed, 1 skipped` backend; `4 passed` frontend).
