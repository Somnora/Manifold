"""Pure: a number with its word. "1 file", "2 files", never "1 file(s)" (Phase 665).
The pages have the same in `dashboard/lib/format.ts`."""


def counted(n: int, what: str, many: str = "") -> str:
    """`many`: where the plural is more than an s at the end."""
    return f"{n:,} {what if n == 1 else many or what + 's'}"
