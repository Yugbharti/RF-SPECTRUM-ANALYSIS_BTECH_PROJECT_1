from fastapi import Header


def get_current_user_id(x_user_id: str | None = Header(default=None)) -> str | None:
    """Read authenticated Neon Auth user ID forwarded by the Next.js proxy."""
    if x_user_id is None:
        return None
    cleaned = x_user_id.strip()
    return cleaned or None
