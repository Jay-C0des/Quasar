with open(r'D:\Quasar\app.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Replace the generation block in ask_gemini
old = """    generation_start = time.perf_counter()
    try:
        text = generate_with_key_fallback(
            lambda model=model: _do_generate_content(model, contents, config),
            min_tier=2,
            max_attempts=3,
            total_timeout_ms=REQUEST_TIMEOUT_MS,
        )
    except Exception as exc:
        error_category = classify_error(exc)
        latency.log_stage(
            "generation",
            latency.elapsed_ms(generation_start),
            success=False,
            model=model,
            selected_model=model,
            thinking_level=thinking_level,
            error_type=type(exc).__name__,
        )
        exc.stage = "plain_generation"
        raise

    latency.log_stage(
        "generation",
        latency.elapsed_ms(generation_start),
        success=True,
        model=model,
        selected_model=model,
        thinking_level=thinking_level,
    )"""

new = """    generation_start = time.perf_counter()
    try:
        text = generate_with_key_fallback(
            lambda key: _call_with_key(key, model, contents, config),
            min_tier=2,
            max_attempts=3,
            total_timeout_ms=REQUEST_TIMEOUT_MS,
        )
    except Exception as exc:
        error_category = classify_error(exc)
        latency.log_stage(
            "generation",
            latency.elapsed_ms(generation_start),
            success=False,
            model=model,
            selected_model=model,
            thinking_level=thinking_level,
            error_type=type(exc).__name__,
        )
        exc.stage = "plain_generation"
        raise

    latency.log_stage(
        "generation",
        latency.elapsed_ms(generation_start),
        success=True,
        model=model,
        selected_model=model,
        thinking_level=thinking_level,
    )"""

if old in content:
    content = content.replace(old, new)
    with open(r'D:\Quasar\app.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print('app.py updated')
else:
    print('Old string not found in app.py')
    # Show what's at the generation location
    idx = content.find('generation_start = time.perf_counter()')
    if idx >= 0:
        print('Found at', idx)
        # Print surrounding lines
        lines = content.split('\n')
        for i in range(max(0, idx//80-2), min(len(lines), idx//80+5)):
            print(f'  line {i+1}: {repr(lines[i][:80])}')
