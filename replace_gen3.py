with open(r'D:\Quasar\app.py', 'r', encoding='utf-8') as f:
    content = f.read()

# Find and replace the generation block
old = """    generation_start = time.perf_counter()
    try:
        response = client.models.generate_content(
            model=model,
            contents=contents,
            config=config,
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
    try:
        text = response_text_or_raise(response, model)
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

if old in content:
    content = content.replace(old, new)
    with open(r'D:\Quasar\app.py', 'w', encoding='utf-8') as f:
        f.write(content)
    print('Replacement done')
else:
    print('Old string not found')
    # Debug: find the generation_start line
    idx = content.find('generation_start = time.perf_counter()')
    print('generation_start found at:', idx)
    if idx >= 0:
        # Print lines around it
        lines = content.split('\n')
        for i in range(max(0, idx//80-2), min(len(lines), idx//80+5)):
            print(f'  line {i}: {repr(lines[i])}')
