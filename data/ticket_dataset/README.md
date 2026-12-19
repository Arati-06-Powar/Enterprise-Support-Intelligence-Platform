# Synthetic Ticket Classification Dataset (Phase 8)

> [!WARNING]
> **100% Synthetic Data:** All rows in `tickets.csv` are generated synthetically using randomized templates, controlled typos, Hinglish snippets, overlapping cross-domain phrases, and ~4% label noise (fixed seed `42`). No real employee or company tickets are included.

## Schema
- `text`: Ticket description (varied length, typos, Hinglish, error fragments, priority cues)
- `category`: One of 8 support categories (`network_vpn`, `password_access`, `hardware`, `software`, `email`, `security_incident`, `hr_request`, `other`)
- `priority`: One of 4 urgency levels (`low`, `medium`, `high`, `critical`)
- `team`: Assigned support team derived from category (`network_ops`, `iam_security`, `workplace_it`, `app_support`, `messaging_ops`, `soc_security`, `hr_operations`, `service_desk`)

## Generation Method & Limitations
- **Method:** `backend/app/ml/generate_dataset.py` produces **1,400 unique rows** (zero duplicate normalized texts) across 8 categories, injecting:
  - Opener/closer phrasing variations and random environment variables (`Windows 11`/`macOS`/`Ubuntu`, apps, locations, room codes)
  - Typo substitutions (`passwrod`, `lpatop`, `outlok`, `certifcate`, `urgnet`, etc.)
  - Short Hinglish messages (e.g., *"wifi nahi chal raha"*, *"password lock ho gaya"*)
  - Ambiguous overlapping cross-category tickets (~12%)
  - ~4% controlled label noise
- **Known Limitations (Why Scores Are Optimistic):**
  - Template-generated datasets have cleaner vocabulary boundaries and less long-tail variation than real enterprise ITSM logs (e.g., Jira/ServiceNow exports).
  - Expect real-world macro F1 to be **10–20 points lower** until retrained on anonymized historical tickets and recalibrated via human-review feedback.

## Regenerate
```powershell
cd "C:\Mega project 2\backend"
.\.venv\Scripts\Activate.ps1
python -m app.ml.generate_dataset
```
