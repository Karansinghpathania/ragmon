

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0")

    if overlap < 0:
        raise ValueError("overlap can not be negative")

    if overlap >= chunk_size:
        raise ValueError("overlap must be less than chunk size")

    chunks = []
    words = text.split()

    if len(words) == 0:
        return chunks

    if len(words) <= chunk_size:
        chunks.append(" ".join(words))
        return chunks

    left = 0
    right = chunk_size
    step_size = chunk_size - overlap

    while left < len(words):
        chunks.append(" ".join(words[left:right]))

        if right >= len(words):
            break

        left += step_size
        right += step_size

    return chunks


if __name__ == "__main__":
    assert chunk_text("") == []
    assert chunk_text("   ") == []

    assert len(chunk_text("one two three four", 2, 0)) == 2

    assert chunk_text(
        "one two three four five",
        3,
        1
    ) == [
        "one two three",
        "three four five"
    ]