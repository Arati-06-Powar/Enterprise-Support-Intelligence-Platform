"""Generator for clearly synthetic multi-page company policy documents (PDF, DOCX, TXT)."""

from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from fpdf import FPDF


@dataclass(frozen=True)
class SampleDocSpec:
    """Metadata and sections for one synthetic sample document."""

    filename: str
    title: str
    department: str
    access_level: str
    sections: tuple[tuple[str, tuple[str, ...]], ...]


SYNTHETIC_SAMPLE_DOCS: tuple[SampleDocSpec, ...] = (
    SampleDocSpec(
        filename="it_password_and_mfa_policy.pdf",
        title="Corporate Password and Multi-Factor Authentication Policy",
        department="it",
        access_level="public",
        sections=(
            (
                "1. Purpose and Scope",
                (
                    "SYNTHETIC POLICY DOCUMENT FOR DEMO AND TESTING ONLY. This policy defines "
                    "enterprise identity hygiene, password complexity, and multi-factor authentication "
                    "requirements across all corporate laptops, SSO portals, email accounts, and VPN "
                    "gateways operated by ExampleCorp IT.",
                    "Every full-time employee, contractor, and support agent must enroll at least two "
                    "authentication factors before accessing internal engineering or HR systems. "
                    "Shared service accounts without individual attribution are prohibited in standard "
                    "employee workflows and require documented security sign-off.",
                ),
            ),
            (
                "2. Password Complexity and Rotation Rules",
                (
                    "Corporate SSO passwords must be at least 14 characters long and combine uppercase "
                    "letters, lowercase letters, digits, and symbols. Passwords must not reuse any of "
                    "the previous 12 credentials, contain the employee username, or match known leaked "
                    "dictionary lists.",
                    "Accounts lock automatically for 15 minutes after 5 consecutive failed sign-in "
                    "attempts. Employees must never write credentials into support tickets, chat logs, "
                    "or plaintext sticky notes. Forced periodic password rotation occurs only when "
                    "compromise is suspected or an identity alert fires.",
                ),
            ),
            (
                "3. Self-Service Password Reset Procedure",
                (
                    "Employees who forget their password can initiate a self-service reset through the "
                    "Identity Portal at identity.example.com using their enrolled FIDO2 hardware key "
                    "or authenticator app push verification.",
                    "If an employee loses both their primary phone and backup recovery codes, the "
                    "employee must submit an IT identity ticket. Support agents are strictly prohibited "
                    "from resetting MFA factors without manager verification and formal human approval "
                    "in the Support Intelligence approval queue.",
                ),
            ),
            (
                "4. Multi-Factor Authentication Enrollment and Recovery",
                (
                    "Approved MFA methods include FIDO2 security keys, corporate authenticator mobile "
                    "apps using TOTP, and biometric passkeys managed through enterprise MDM. SMS text "
                    "codes are disabled for production cloud consoles and HR portals due to SIM-swap risk.",
                    "During onboarding, new hires receive 10 single-use recovery codes stored in the "
                    "company password manager. Whenever a recovery code is consumed, IT recommends "
                    "re-registering a hardware backup key within 48 hours and auditing recent sign-in "
                    "sessions for unfamiliar IP locations or browser fingerprints.",
                ),
            ),
            (
                "5. Privileged Account Escalation and Audit",
                (
                    "Administrative accounts used by IT infrastructure engineers and platform admins "
                    "must remain separate from daily email accounts. Elevation requires just-in-time "
                    "approval logging ticket ID, requester identity, approver identity, and expiry.",
                    "All password reset approvals, MFA bypass tokens, and account unlock actions are "
                    "recorded in immutable audit tables with timestamps and correlation IDs for "
                    "quarterly security reviews and incident forensics.",
                ),
            ),
        ),
    ),
    SampleDocSpec(
        filename="wifi_and_vpn_troubleshooting.txt",
        title="Corporate Wi-Fi and VPN Troubleshooting Runbook",
        department="it",
        access_level="public",
        sections=(
            (
                "# Corporate Wi-Fi Onboarding (CorpNet-Secure)",
                (
                    "SYNTHETIC POLICY DOCUMENT FOR DEMO AND TESTING ONLY. Corporate offices broadcast "
                    "two wireless networks: CorpNet-Secure for managed laptops using 802.1X EAP-TLS "
                    "certificates and CorpNet-Guest for personal mobile devices and visitors.",
                    "Before troubleshooting Wi-Fi drops, confirm your laptop shows the CorpNet-Secure "
                    "SSID rather than CorpNet-Guest. Managed laptops attempting to use CorpNet-Guest "
                    "cannot reach internal Git repositories, ticket queues, or intranet wikis.",
                ),
            ),
            (
                "## Resolving 802.1X Certificate and Roaming Errors",
                (
                    "If CorpNet-Secure prompts repeatedly for a username and password, your device "
                    "client certificate may be expired or missing from the local keychain. Open the "
                    "Company Device Agent and click Sync Certificates while connected via Ethernet or "
                    "mobile hotspot.",
                    "On Windows laptops experiencing frequent disconnections between conference rooms, "
                    "disable aggressive power-saving on the wireless adapter in Device Manager and "
                    "flush stale network caches using ipconfig /flushdns followed by renewing DHCP.",
                ),
            ),
            (
                "## Enterprise VPN Connection and Split-Tunnel Diagnostics",
                (
                    "Remote employees must connect to the CorpVPN gateway closest to their region "
                    "before opening staging databases, CI runners, or internal admin tools. Split "
                    "tunneling routes corporate 10.x subnets through the encrypted tunnel while keeping "
                    "video calls on the local broadband link.",
                    "If VPN authentication hangs at Waiting for MFA, verify your system clock matches "
                    "network time within 30 seconds because TOTP tokens fail on skewed clocks. Also "
                    "check whether captive portals at hotels or airports are intercepting TLS traffic.",
                ),
            ),
            (
                "## Escalating Persistent Network Incidents",
                (
                    "When self-service checks fail, attach the VPN diagnostic bundle, output of "
                    "nslookup internal.example.com, approximate timestamps, and office floor or ISP "
                    "name to a new IT network ticket so Level 2 engineers can inspect RADIUS logs.",
                ),
            ),
        ),
    ),
    SampleDocSpec(
        filename="remote_work_and_wfh_policy.docx",
        title="Remote Work and Work From Home (WFH) Policy",
        department="hr",
        access_level="internal",
        sections=(
            (
                "1. Hybrid Work Eligibility and Core Hours",
                (
                    "SYNTHETIC POLICY DOCUMENT FOR DEMO AND TESTING ONLY. Full-time employees who have "
                    "completed their initial 30-day onboarding may work from home up to three days "
                    "per week with manager alignment. Fully remote roles are designated in offer letters.",
                    "Core collaboration hours run from 10:00 AM to 4:00 PM in the team's primary time "
                    "zone. Employees working remotely must remain reachable on enterprise chat and keep "
                    "their calendar availability updated for sprint ceremonies and incident response.",
                ),
            ),
            (
                "2. Home Office Equipment Stipend and Ergonomics",
                (
                    "ExampleCorp provides a one-time synthetic home-office stipend of 600 USD equivalent "
                    "for an ergonomic chair, external monitor, or headset after manager approval. "
                    "Receipts must be submitted within 45 days of purchase through the Expense Portal.",
                    "Corporate laptops remain company property and must use full-disk encryption, screen "
                    "auto-lock within 5 minutes, and approved endpoint protection. Printing confidential "
                    "documents at home is discouraged unless explicitly approved for legal review.",
                ),
            ),
            (
                "3. Temporary Work From Another Location",
                (
                    "Employees wishing to work temporarily from a different city or country for up to "
                    "15 business days per calendar year must submit an HR mobility request at least 14 "
                    "days in advance so tax, payroll, and VPN geolocation rules can be verified.",
                    "Working from embargoed jurisdictions or unapproved public kiosks without VPN is "
                    "strictly prohibited and triggers an automatic security review.",
                ),
            ),
        ),
    ),
    SampleDocSpec(
        filename="hr_compensation_and_disciplinary_guidelines.pdf",
        title="HR Compensation Bands and Disciplinary Escalation Guidelines",
        department="hr",
        access_level="hr-restricted",
        sections=(
            (
                "1. Confidentiality and Restricted Distribution",
                (
                    "SYNTHETIC HR-RESTRICTED DOCUMENT FOR DEMO AND ACL TESTING ONLY. This document "
                    "contains internal HR compensation band rules and formal performance escalation "
                    "workflows. Access is strictly limited to HR specialists and platform admins.",
                    "Standard employees and IT support agents must never receive chunks or answers "
                    "retrieved from this file through the employee assistant.",
                ),
            ),
            (
                "2. Annual Compensation Calibration Bands",
                (
                    "Base salary adjustments during the April review cycle are bounded between 3 percent "
                    "and 12 percent based on level band positioning and calibrated performance ratings. "
                    "Out-of-band retention grants require VP People and Finance sign-off.",
                    "Pay transparency ranges are published internally only as summarized band midpoints; "
                    "individual employee compensation records remain restricted inside HRIS.",
                ),
            ),
            (
                "3. Formal Performance Improvement and Disciplinary Steps",
                (
                    "Before issuing a written warning or 45-day Performance Improvement Plan, managers "
                    "must partner with an HR Business Partner to review documented coaching milestones "
                    "and ensure objective, measurable expectations.",
                    "Immediate suspension cases involving severe security violations or policy breaches "
                    "require dual approval by HR Lead and Legal Counsel, with IT access revocation "
                    "scheduled through a restricted offboarding ticket.",
                ),
            ),
        ),
    ),
)


def _default_sample_dir() -> Path:
    """Resolve data/sample_documents relative to the repository root."""
    return Path(__file__).resolve().parents[3] / "data" / "sample_documents"


def _write_pdf(target: Path, spec: SampleDocSpec) -> None:
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=18)
    pdf.add_page()

    pdf.set_font("Helvetica", "B", 15)
    pdf.multi_cell(0, 8, spec.title)
    pdf.set_font("Helvetica", "I", 10)
    pdf.cell(
        0,
        7,
        f"Department: {spec.department.upper()} | Access Level: {spec.access_level}",
        new_x="LMARGIN",
        new_y="NEXT",
    )
    pdf.ln(4)

    for idx, (heading, paragraphs) in enumerate(spec.sections):
        if idx > 0 and idx % 2 == 0:
            # Force multi-page layout so page_number metadata spans pages 1..3.
            pdf.add_page()
        pdf.set_font("Helvetica", "B", 12)
        pdf.multi_cell(0, 7, heading)
        pdf.ln(1)
        pdf.set_font("Helvetica", "", 11)
        for para in paragraphs:
            pdf.multi_cell(0, 6, para)
            pdf.ln(3)

    pdf.output(str(target))


def _write_docx(target: Path, spec: SampleDocSpec) -> None:
    doc = DocxDocument()
    doc.add_heading(spec.title, level=0)
    doc.add_paragraph(
        f"Department: {spec.department.upper()} | Access Level: {spec.access_level}"
    )

    for idx, (heading, paragraphs) in enumerate(spec.sections):
        if idx == 2:
            doc.add_page_break()
        doc.add_heading(heading, level=1)
        for para in paragraphs:
            doc.add_paragraph(para)

    table = doc.add_table(rows=2, cols=3)
    headers = ("Item", "Limit", "Approver")
    values = ("Home Office Stipend", "600 USD", "Direct Manager")
    for col_idx, text in enumerate(headers):
        table.rows[0].cells[col_idx].text = text
    for col_idx, text in enumerate(values):
        table.rows[1].cells[col_idx].text = text

    doc.save(str(target))


def _write_txt(target: Path, spec: SampleDocSpec) -> None:
    lines: list[str] = [
        f"# {spec.title}",
        f"Department: {spec.department.upper()} | Access Level: {spec.access_level}",
        "",
    ]
    for idx, (heading, paragraphs) in enumerate(spec.sections):
        if idx == 2:
            lines.append("\f")
        lines.append(heading)
        lines.append("")
        for para in paragraphs:
            lines.append(para)
            lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8")


def generate_sample_documents(output_dir: Path | None = None) -> list[Path]:
    """Write all synthetic policy documents (PDF, DOCX, TXT) to output_dir."""
    target_dir = output_dir or _default_sample_dir()
    target_dir.mkdir(parents=True, exist_ok=True)

    written: list[Path] = []
    for spec in SYNTHETIC_SAMPLE_DOCS:
        out_path = target_dir / spec.filename
        if spec.filename.endswith(".pdf"):
            _write_pdf(out_path, spec)
        elif spec.filename.endswith(".docx"):
            _write_docx(out_path, spec)
        else:
            _write_txt(out_path, spec)
        written.append(out_path)
    return written


def main() -> None:
    """CLI entrypoint: python -m app.ingestion.generate_samples."""
    paths = generate_sample_documents()
    for path in paths:
        print(f"Generated: {path}")


if __name__ == "__main__":
    main()
