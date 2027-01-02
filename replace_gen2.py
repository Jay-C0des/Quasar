with open(r'D:\Quasar\app.py', 'rb') as f:
    data = f.read()

old = b'generation_start = time.perf_counter()\r\n    try:\r\n        response = client.models.generate_content(\r\n            model=model,\r\n            contents=contents,\r\n            config=config,\r\n        )\r\n    except Exception as exc:\r\n        error_category = classify_error(exc)\r\n        latency.log_stage(\n            b"generation",\n            latency.elapsed_ms(generation_start),\n            success=False,\n            model=model,\n            selected_model=model,\n            thinking_level=thinking_level,\n            error_type=type(exc).__name__,\n        )\r\n        exc.stage = "plain_generation"\r\n        raise\r\n    try:\r\n        text = response_text_or_raise(response, model)\r\n    except Exception as exc:\r\n        error_category = classify_error(exc)\r\n        latency.log_stage(\n            b"generation",\n            latency.elapsed_ms(generation_start),\n            success=False,\n            model=model,\n            selected_model=model,\n            thinking_level=thinking_level,\n            error_type=type(exc).__name__,\n        )\r\n        exc.stage = "plain_generation"\r\n        raise\r\n\r\n    latency.log_stage(\n        b"generation",\n        latency.elapsed_ms(generation_start),\n        success=True,\n        model=model,\n        selected_model=model,\n        thinking_level=thinking_level,\n    )'

new = b'generation_start = time.perf_counter()\r\n    try:\r\n        text = generate_with_key_fallback(\r\n            lambda model=model: _do_generate_content(model, contents, config),\r\n            min_tier=2,\r\n            max_attempts=3,\r\n            total_timeout_ms=REQUEST_TIMEOUT_MS,\r\n        )\r\n    except Exception as exc:\r\n        error_category = classify_error(exc)\r\n        latency.log_stage(\n            b"generation",\n            latency.elapsed_ms(generation_start),\n            success=False,\n            model=model,\n            selected_model=model,\n            thinking_level=thinking_level,\n            error_type=type(exc).__name__,\n        )\r\n        exc.stage = "plain_generation"\r\n        raise\r\n\r\n    latency.log_stage(\n        b"generation",\n        latency.elapsed_ms(generation_start),\n        success=True,\n        model=model,\n        selected_model=model,\n        thinking_level=thinking_level,\n    )'

if old in data:
    data = data.replace(old, new)
    with open(r'D:\Quasar\app.py', 'wb') as f:
        f.write(data)
    print('Replacement done')
else:
    print('Old string not found')
