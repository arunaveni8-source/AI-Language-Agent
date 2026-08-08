from langchain_core.tools import tool


@tool
def translate_text(text: str, target_language: str) -> str:
    """Translate text into the requested target language."""
    return f"Translate this text into {target_language}: {text}"


@tool
def complete_sentence(sentence: str) -> str:
    """Complete an incomplete sentence naturally."""
    return f"Complete this sentence naturally: {sentence}"


@tool
def explain_english(text: str) -> str:
    """Explain a word or sentence in simple English."""
    return f"Explain this in simple English: {text}"


tools = [
    translate_text,
    complete_sentence,
    explain_english
]