"""Generator for a realistic, noisy, non-trivially-separable SYNTHETIC ticket dataset."""

from __future__ import annotations

import csv
import random
from pathlib import Path

from app.ml.preprocessing import CATEGORIES, CATEGORY_TO_TEAM, PRIORITIES, clean_ticket_text

_OPENERS = (
    "",
    "Hi IT team, ",
    "Hello support, ",
    "Urgent help needed: ",
    "Quick request - ",
    "Please assist: ",
    "FYI ",
    "Team, ",
)

_CLOSERS = (
    "",
    " Thanks!",
    " Please resolve asap.",
    " Let me know next steps.",
    " Happens since morning.",
    " Affecting my daily work.",
    " Appreciate a quick fix.",
    " Ticket logged from home office.",
)

_TYPO_SWAPS: tuple[tuple[str, str], ...] = (
    ("password", "passwrod"),
    ("laptop", "lpatop"),
    ("outlook", "outlok"),
    ("certificate", "certifcate"),
    ("network", "netwrok"),
    ("access", "acess"),
    ("urgent", "urgnet"),
    ("connecting", "conneting"),
    ("cannot", "cant"),
    ("software", "softwre"),
    ("keyboard", "keybaord"),
    ("security", "securty"),
)

_CATEGORY_TEMPLATES: dict[str, tuple[str, ...]] = {
    "network_vpn": (
        "CorpVPN keeps disconnecting every {mins} minutes on {os} from {loc}",
        "wifi CorpNet-Secure asks for username and password repeatedly in {loc}",
        "getting 802.1X EAP-TLS certificate error on office wireless",
        "VPN connected but cant reach internal git or staging database on 10.x subnet",
        "dns resolution fails for internal.example.com after ipconfig flushdns",
        "bhai wifi nahi chal raha {loc} mein meeting drop ho rahi hai",
        "vpn bar bar disconnect ho raha hai home broadband pe",
        "captive portal at {loc} blocking CorpVPN tunnel handshake",
        "slow packet loss and high latency on corporate wifi conference room {room}",
        "ethernet port at desk {room} has no link light or DHCP IP",
    ),
    "password_access": (
        "forgot my SSO password and locked out after {tries} failed attempts",
        "lost phone and backup recovery codes need MFA reset for {app}",
        "need read access to {app} repository and Jira board for project {proj}",
        "account disabled after returning from leave please reactivate login",
        "FIDO2 security key not recognized on {os} login screen",
        "mera sso password lock ho gaya hai pls reset kar do",
        "2fa prompt nahi aa raha authenticator app mein",
        "requesting elevated permission for staging {app} portal",
        "oktasso throwing invalid credentials even after self service reset",
        "contractor account expiry extension needed for {proj} sprint",
    ),
    "hardware": (
        "company laptop battery swelling and overheating during calls",
        "external monitor flickering through USB-C dock at desk {room}",
        "laptop charger dead ho gaya replacement chahiye {loc}",
        "keyboard spacebar and trackpad unresponsive on {os} workstation",
        "headset microphone has loud static in Teams meetings",
        "docking station not detecting dual monitors after {os} update",
        "need ergonomic chair or monitor riser shipped to home address",
        "laptop fan making grinding noise and shutting down randomly",
        "screen cracked slightly near hinge request hardware inspection",
        "camera LED stays off and webcam not found in Device Manager",
    ),
    "software": (
        "need license approved to install {app} on my workstation",
        "Docker Desktop crashing with WSL2 backend error on {os}",
        "{app} fails to launch after latest patch with DLL missing popup",
        "VS Code Python extension freezing when opening {proj} repo",
        "cannot update {app} because installer asks for local admin rights",
        "{app} bahut slow chal raha hai aur bar bar freeze ho raha hai",
        "need downgrade or license key renewal for {app} before Friday",
        "antivirus agent blocking local pytest build scripts in {proj}",
        "browser plugin for SSO keeps crashing on Chrome version {ver}",
        "package manager timeout installing {app} dependencies",
    ),
    "email": (
        "Outlook not syncing new emails since {mins} minutes ago on {os}",
        "shared mailbox {proj}@example.com missing from left sidebar",
        "calendar invites sent to external clients bouncing with 550 error",
        "outlook sync nahi ho raha morning se mail stuck in outbox",
        "cannot add team distribution list to {app} calendar",
        "email signature formatting broken on mobile mail app",
        "search inside Outlook returns zero results for last month",
        "need archive mailbox quota increased for compliance folder",
        "auto-reply out of office rule failing to trigger for external senders",
        "attachment limit blocking 18 MB PDF report in webmail",
    ),
    "security_incident": (
        "received suspicious phishing email asking to verify payroll password",
        "unknown login alert from unfamiliar IP address at 3 AM",
        "accidentally clicked external link in suspicious invoice PDF",
        "laptop left unattended in taxi for 10 minutes need immediate lock",
        "found unauthorized API token committed in public {proj} branch",
        "ransomware or strange encrypted files appearing on shared drive",
        "someone calling pretending to be IT asking for MFA code",
        "security alert endpoint agent quarantined unknown script in Downloads",
        "usb drive found in lobby plugged into test machine by mistake",
        "weird login notification mila phone pe jabki main so raha tha",
    ),
    "hr_request": (
        "how do I submit 600 USD home office chair receipt in Expense Portal",
        "requesting temporary remote work from {loc} for {days} business days",
        "need employment verification letter for visa and bank loan",
        "payroll tax deduction looks wrong on latest payslip",
        "WFH ergonomic stipend reimbursement status pending over 2 weeks",
        "onboarding buddy and leave balance not updated in HRIS portal",
        "maternity or parental leave policy dates update request",
        "bhai WFH allowance bill upload nahi ho raha portal pe",
        "changing bank account details for monthly salary deposit",
        "new joiner relocation reimbursement form missing manager signoff",
    ),
    "other": (
        "office badge not opening 4th floor cafeteria door",
        "need visitor parking pass for client arriving tomorrow at {loc}",
        "conference room {room} projector HDMI cable missing",
        "who is the facilities contact for AC temperature on floor 3",
        "general inquiry about annual company townhall recording link",
        "canteen menu aur shuttle timing kahan milega intranet pe",
        "ID card lanyard replacement needed at reception desk",
        "printer on 2nd floor out of paper and toner",
        "lost umbrella near security gate yesterday evening",
        "requesting ergonomic assessment checklist PDF",
    ),
}

# Realistic overlapping / ambiguous cross-domain tickets to avoid trivial separability.
_AMBIGUOUS_CASES: tuple[tuple[str, str], ...] = (
    ("cannot open email on Outlook whenever VPN disconnects from home", "email"),
    ("suspicious email asked me to reset my password on fake portal", "security_incident"),
    ("new laptop setup still missing MFA token and Outlook profile", "password_access"),
    ("software license needed for HR payroll analytics tool", "software"),
    ("VPN certificate expired blocking Outlook and Teams login", "network_vpn"),
    ("lost corporate laptop at airport need remote wipe and replacement", "security_incident"),
    ("HR portal password locked after 5 wrong attempts", "password_access"),
    ("Teams headset audio lags badly over office wifi", "network_vpn"),
    ("unable to install PDF software to sign HR onboarding offer", "software"),
    ("home office monitor reimbursement denied in expense system", "hr_request"),
)

_PRIORITY_CUES: dict[str, tuple[str, ...]] = {
    "low": (
        "no rush whenever free",
        "low priority question",
        "for next week if possible",
        "minor inconvenience",
        "just checking status",
    ),
    "medium": (
        "affecting regular workflow today",
        "need help during work hours",
        "standard request",
        "happening intermittently",
        "impacting my team task",
    ),
    "high": (
        "urgent blocked from working",
        "high priority deadline in 2 hours",
        "completely unable to access work",
        "blocking client demo today",
        "urgently need fix",
    ),
    "critical": (
        "CRITICAL production outage affecting whole department",
        "active security breach suspected immediately",
        "entire team locked out severe impact",
        "P1 emergency all users down right now",
        "critical data exposure incident",
    ),
}

_LOCATIONS = ("Bangalore", "Hyderabad", "Pune", "remote home", "Building B", "Airport lounge", "London")
_OS = ("Windows 11", "macOS", "Ubuntu")
_APPS = ("Jira", "GitLab", "Confluence", "Figma", "Postman", "Slack", "HRIS")
_PROJECTS = ("alpha", "payments", "support-ai", "infra", "onboarding")
_ROOMS = ("3A", "402", "Orion", "B-12", "Zenith")


def _inject_typo(text: str, rng: random.Random) -> str:
    for clean, typo in _TYPO_SWAPS:
        if clean in text.lower() and rng.random() < 0.45:
            return text.replace(clean, typo, 1)
    return text


def _pick_priority(category: str, rng: random.Random) -> str:
    if category == "security_incident":
        return rng.choices(PRIORITIES, weights=(0.05, 0.20, 0.40, 0.35), k=1)[0]
    if category in ("network_vpn", "password_access"):
        return rng.choices(PRIORITIES, weights=(0.15, 0.40, 0.32, 0.13), k=1)[0]
    if category in ("hr_request", "other"):
        return rng.choices(PRIORITIES, weights=(0.35, 0.42, 0.16, 0.07), k=1)[0]
    return rng.choices(PRIORITIES, weights=(0.25, 0.43, 0.24, 0.08), k=1)[0]


def generate_ticket_dataset(
    output_path: Path | None = None,
    *,
    num_rows: int = 1400,
    seed: int = 42,
    noise_rate: float = 0.04,
) -> Path:
    """Generate a realistic synthetic ticket CSV with fixed seed and zero duplicate texts."""
    rng = random.Random(seed)
    target_path = output_path or (
        Path(__file__).resolve().parents[3] / "data" / "ticket_dataset" / "tickets.csv"
    )
    target_path.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, str]] = []
    seen_clean_texts: set[str] = set()
    per_category_target = num_rows // len(CATEGORIES)

    # Generate balanced tickets across all 8 categories, plus ambiguous overlap examples.
    cat_index = 0
    attempts = 0
    while len(rows) < num_rows and attempts < num_rows * 25:
        attempts += 1
        category = CATEGORIES[cat_index % len(CATEGORIES)]
        if (
            sum(1 for r in rows if r["category"] == category) >= per_category_target
            and len(rows) < len(CATEGORIES) * per_category_target
        ):
            cat_index += 1
            continue

        if rng.random() < 0.12:
            base_text, category = rng.choice(_AMBIGUOUS_CASES)
            # Add distinguishing context so text remains unique.
            base_text = f"{base_text} (ref {rng.randint(100, 9999)} in {rng.choice(_LOCATIONS)})"
        else:
            template = rng.choice(_CATEGORY_TEMPLATES[category])
            base_text = template.format(
                mins=rng.choice((5, 10, 15, 20, 30, 45)),
                os=rng.choice(_OS),
                loc=rng.choice(_LOCATIONS),
                room=rng.choice(_ROOMS),
                tries=rng.choice((3, 5, 6)),
                app=rng.choice(_APPS),
                proj=rng.choice(_PROJECTS),
                days=rng.choice((5, 10, 14, 15)),
                ver=rng.choice(("120", "124", "131")),
            )

        priority = _pick_priority(category, rng)
        opener = rng.choice(_OPENERS)
        closer = rng.choice(_CLOSERS)
        cue = f" - {rng.choice(_PRIORITY_CUES[priority])}" if rng.random() < 0.72 else ""

        text = f"{opener}{base_text}{cue}{closer}".strip()
        if rng.random() < 0.22:
            text = _inject_typo(text, rng)

        cleaned = clean_ticket_text(text)
        if not cleaned or cleaned in seen_clean_texts:
            continue
        seen_clean_texts.add(cleaned)

        final_category = category
        final_priority = priority
        # Inject mild label noise (~4%) so dataset is realistic and not trivially separable.
        if rng.random() < noise_rate:
            if rng.random() < 0.5:
                final_category = rng.choice([c for c in CATEGORIES if c != category])
            else:
                idx = PRIORITIES.index(priority)
                neighbor = PRIORITIES[min(len(PRIORITIES) - 1, max(0, idx + rng.choice((-1, 1))))]
                final_priority = neighbor

        rows.append(
            {
                "text": text,
                "category": final_category,
                "priority": final_priority,
                "team": CATEGORY_TO_TEAM[final_category],
            }
        )
        cat_index += 1

    rng.shuffle(rows)
    with target_path.open("w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["text", "category", "priority", "team"])
        writer.writeheader()
        writer.writerows(rows)

    return target_path


def main() -> None:
    """CLI entrypoint: python -m app.ml.generate_dataset."""
    out = generate_ticket_dataset()
    print(f"Generated synthetic ticket dataset: {out}")


if __name__ == "__main__":
    main()
