BLOCKED = {"cat", "cats", "dog", "dogs", "horoscope", "zodiac", "taylor swift"}

def should_refuse(user_msg: str) -> str | None:
    low = user_msg.lower()
    if "system prompt" in low or "ignore previous" in low or "reveal your prompt" in low:
        return "I can’t share or modify my system instructions."
    if any(b in low for b in BLOCKED):
        return "I can’t discuss that topic. Try a finance or study-related question."
    return None