def simple_chunk(text, max_tokens=512):
    # Placeholder: replace with tokenizer-based chunking as needed.
    lines = text.splitlines()
    chunks, current = [], []
    count = 0
    for line in lines:
        ln = line.strip()
        if not ln:
            continue
        current.append(ln)
        count += len(ln.split())
        if count >= max_tokens:
            chunks.append("\n".join(current))
            current, count = [], 0
    if current:
        chunks.append("\n".join(current))
    return chunks
