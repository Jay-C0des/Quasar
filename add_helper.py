with open(r'D:\Quasar\ai_gateway.py', 'r', encoding='utf-8') as f:
    content = f.read()

old = """def _release_key_probe(slot: int):
    with _KEY_LOCK:
        _KEY_PROBE_IN_FLIGHT.pop(slot, None)


def _generate_original"""

new = """def _release_key_probe(slot: int):
    with _KEY_LOCK:
        _KEY_PROBE_IN_FLIGHT.pop(slot, None)


def _call_with_key(key: str, model: str, contents: Any, config: Any) -> str:
    """Make a Gemini GenerateContent call using the given API key.

    Creates a temporary client with ``key`` and returns the user-visible text.
    Designed to be used as ``call_fn`` with ``generate_with_key_fallback``.
    """
    from google import genai as _genai_client
    client = _genai_client.Client(api_key=key)
    response = client.models.generate_content(
        model=model,
        contents=contents,
        config=config,
    )
    text = (getattr(response, "text", "") or "").strip()
    return text


def _generate_original"""

if old in content:
    content = content.replace(old, new)
    with open(r'D:\Quasar\ai_gateway.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print('Helper added')
else:
    print('Old string not found')
    idx = content.find('def _release_key_probe(slot: int):')
    if idx >= 0:
        print('Found at', idx)
        print(repr(content[idx:idx+100]))
