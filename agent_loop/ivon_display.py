# AI_OWNED
"""Ivon's Python adaptations of OpenAI Codex TUI components (Apache-2.0).
Upstream revision, modifications, copyright and license are in licenses/codex/.
"""

COMMANDS = {
    "/model": "Choose the model and thinking setting",
    "/settings": "Edit session settings",
    "/status": "Show workspace, model and session usage",
    "/help": "Show keyboard shortcuts",
    "/exit": "End this session",
}
MAX_POPUP_ROWS = 8


def matching_commands(draft: str) -> list[str]:
    """Codex command_popup: exact matches first, followed by case-insensitive prefixes."""
    if not draft.startswith("/") or any(c.isspace() for c in draft):
        return []
    prefix = draft.lower()
    matches = [name for name in COMMANDS if name.startswith(prefix)]
    return sorted(matches, key=lambda name: name != prefix)[:MAX_POPUP_ROWS]


def elapsed_compact(seconds: int) -> str:
    minutes, seconds = divmod(seconds, 60)
    if not minutes:
        return f"{seconds}s"
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h {minutes:02}m {seconds:02}s"
    return f"{minutes}m {seconds:02}s"


def compact_tokens(value: int) -> str:
    """Port of Codex status/helpers.rs, including promotion at rounding boundaries."""
    if value < 1000:
        return str(max(value, 0))
    for threshold, divisor, suffix in ((999_500_000_000, 10**12, "T"), (999_500_000, 10**9, "B"),
                                        (999_500, 10**6, "M"), (1000, 1000, "K")):
        if value >= threshold:
            scaled = value / divisor
            decimals = 2 if scaled < 10 else 1 if scaled < 100 else 0
            number = f"{scaled:.{decimals}f}"
            return (number.rstrip("0").rstrip(".") if "." in number else number) + suffix
