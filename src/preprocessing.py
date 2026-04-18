def clean_text(text):
    if not isinstance(text, str):
        text = str(text)

    text = text.lower()
    import re
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    return text