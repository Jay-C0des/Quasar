with open(r'D:\Quasar\step5_generate.py', 'r', encoding='utf-8') as f:
    content = f.read()

# The section to replace: from def call_fn through the gw_generate call
old = '''    def call_fn(m, timeout_ms=None):
        parts = [types.Part(text=prompt)]
        for f in image_files or []:
            if f.get("fileData") and f.get("fileMime"):
                parts.append(types.Part.from_bytes(
                    data=base64.b64decode(f["fileData"]),
                    mime_type=f["fileMime"],
                ))
        effective_timeout = int(timeout_ms) if timeout_ms is not None else int(timeout)
        try:
            response = client.models.generate_content(
                model=m,
                contents=[types.Content(role="user", parts=parts)],
                config=_build_config(m, temperature, max_tokens, effective_timeout,
                                     thinking_level=thinking_level),
        except Exception as exc:
            if image_files and _is_image_unsupported(exc):
                exc.image_incompatible = True
            raise
        return response_text_or_raise(response, m)

    t1 = time.time()
    gen_start = time.perf_counter()
    effective_thinking = normalize_thinking_level(model, thinking_level) if supports_thinking(model) else None
    try:
        text, used = gw_generate(
            call_fn, models,
            min_tier=min_tier,
            attempt_timeout_ms=ATTEMPT_TIMEOUT * 1000,
            total_timeout_ms=TOTAL_TIMEOUT_MS,
        )'''

new = '''    def call_fn(m, timeout_ms=None):
        # Accept model name for gw_generate compatibility, or key for key fallover
        if isinstance(m, str) and m in _GEMINI_KEYS:
            from ai_gateway import _call_with_key
            # Use key-based call; model/contents/config captured below
            pass
        parts = [types.Part(text=prompt)]
        for f in image_files or []:
            if f.get("fileData") and f.get("fileMime"):
                parts.append(types.Part.from_bytes(
                    data=base64.b64decode(f["fileData"]),
                    mime_type=f["fileMime"],
                ))
        effective_timeout = int(timeout_ms) if timeout_ms is not None else int(timeout)
        try:
            response = client.models.generate_content(
                model=m,
                contents=[types.Content(role="user", parts=parts)],
                config=_build_config(m, temperature, max_tokens, effective_timeout,
                                     thinking_level=thinking_level),
        except Exception as exc:
            if image_files and _is_image_unsupported(exc):
                exc.image_incompatible = True
            raise
        return response_text_or_raise(response, m)

    t1 = time.time()
    gen_start = time.perf_counter()
    effective_thinking = normalize_thinking_level(model, thinking_level) if supports_thinking(model) else None
    # Use key fallover when keys are configured; otherwise use model fallback
    if _GEMINI_KEYS:
        try:
            text = generate_with_key_fallback(
                lambda key: _call_with_key(key, model, [types.Content(role="user", parts=[
                    types.Part(text=prompt)
                ] + ([] if not image_files else [
                    types.Part.from_bytes(
                        data=base64.b64decode(f["fileData"]),
                        mime_type=f["fileMime"]
                    ) for f in image_files or []
                ]), config]),
                min_tier=min_tier,
                max_attempts=3,
                total_timeout_ms=TOTAL_TIMEOUT_MS,
            )
        except Exception as exc:
            latency.log_stage(
                "generation",
                latency.elapsed_ms(gen_start),
                success=False,
                model=model,
                selected_model=model,
                thinking_level=effective_thinking,
                min_tier=min_tier,
                error_type=type(exc).__name__,
            )
            raise
    else:
        try:
            text, used = gw_generate(
                call_fn, models,
                min_tier=min_tier,
                attempt_timeout_ms=ATTEMPT_TIMEOUT * 1000,
                total_timeout_ms=TOTAL_TIMEOUT_MS,
            )
        except Exception as exc:
            latency.log_stage(
                "generation",
                latency.elapsed_ms(gen_start),
                success=False,
                model=model,
                selected_model=model,
                thinking_level=effective_thinking,
                min_tier=min_tier,
                error_type=type(exc).__name__,
            )
            raise'''

if old in content:
    content = content.replace(old, new)
    with open(r'D:\Quasar\step5_generate.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print('step5_generate.py updated')
else:
    print('Old string not found in step5_generate.py')
    # Show what's at the generation location
    idx = content.find('def call_fn(m, timeout_ms=None):')
    if idx >= 0:
        print('Found at', idx)
    else:
        print('Not found at all')
