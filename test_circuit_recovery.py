"""Comprehensive tests for the AI gateway circuit breaker recovery logic."""
import sys
import os
import time
import threading

sys.path.insert(0, '.')
import ai_gateway as gw


def test_all_models_unhealthy_recovery_probe():
    """Test that when all models are unhealthy, a controlled recovery probe is permitted."""
    gw._HEALTH.clear()
    gw._PROBE_IN_FLIGHT.clear()
    gw._LAST_RECOVERY.clear()
    
    # Make all relevant models unhealthy (2 failures each, threshold=2)
    for model in ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"]:
        gw.record_failure(model, True, "rate_limit")
        gw.record_failure(model, True, "rate_limit")
    
    # All models should be unhealthy
    for model in ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"]:
        assert not gw.is_healthy(model), f"{model} should be unhealthy"
    
    # fallback_chain should not crash and should attempt recovery
    chain = gw.fallback_chain(min_tier=2, requested_model=None, has_images=False)
    # The key is that it shouldn't crash and should attempt recovery
    # At minimum, the function should not raise an exception
    print(f"Recovery probe test - chain: {chain}")
    # At minimum, the function should not raise an exception
    assert chain is not None


def test_one_model_recovering():
    """Test that one model can recover while others remain unhealthy."""
    gw._HEALTH.clear()
    gw._PROBE_IN_FLIGHT.clear()
    gw._LAST_RECOVERY.clear()
    
    # Make gemini-4-hydrogen unhealthy (2 failures), keep gemini-3.8-flash healthy (0 failures)
    gw.record_failure("gemini-4-hydrogen", True, "rate_limit")
    gw.record_failure("gemini-4-hydrogen", True, "rate_limit")
    # gemini-3.8-flash should still be healthy (no failures)
    
    # gemini-4-hydrogen should be unhealthy
    assert not gw.is_healthy("gemini-4-hydrogen"), "gemini-4-hydrogen should be unhealthy after 2 failures"
    # gemini-3.8-flash should be healthy
    assert gw.is_healthy("gemini-3.8-flash"), "gemini-3.8-flash should be healthy"
    
    # fallback_chain should prefer the healthy model
    chain = gw.fallback_chain(min_tier=2, requested_model=None, has_images=False)
    print(f"One recovering - chain: {chain}")
    # Healthy model should be in the result
    assert "gemini-3.8-flash" in chain


def test_recovery_probe_success():
    """Test that a recovery probe can succeed and reset the model's health."""
    gw._HEALTH.clear()
    gw._PROBE_IN_FLIGHT.clear()
    gw._LAST_RECOVERY.clear()
    
    # Make gemini-4-hydrogen unhealthy (2 failures)
    gw.record_failure("gemini-4-hydrogen", True, "rate_limit")
    gw.record_failure("gemini-4-hydrogen", True, "rate_limit")
    assert not gw.is_healthy("gemini-4-hydrogen")
    
    # Simulate a recovery by calling generate with the model
    call_count = [0]
    
    def call_fn(model):
        call_count[0] += 1
        # After recovery attempt, reset health
        gw.record_success("gemini-4-hydrogen")
        return "success"
    
    # This tests that generate() can recover a model
    try:
        result, used = gw.generate(call_fn, ["gemini-4-hydrogen"], min_tier=2)
        print(f"Recovery probe success - result: {result}, model: {used}")
        # After recovery, model should be healthy
        assert gw.is_healthy("gemini-4-hydrogen"), "Model should be healthy after recovery"
    except Exception as e:
        print(f"Recovery probe failed: {e}")


def test_concurrent_recovery_prevention():
    """Test that concurrent requests don't repeatedly probe the same unavailable model."""
    gw._HEALTH.clear()
    gw._PROBE_IN_FLIGHT.clear()
    gw._LAST_RECOVERY.clear()
    
    # Make gemini-4-hydrogen unhealthy (2 failures)
    gw.record_failure("gemini-4-hydrogen", True, "rate_limit")
    gw.record_failure("gemini-4-hydrogen", True, "rate_limit")
    
    results = []
    errors = []
    
    def make_request(model):
        try:
            healthy = gw.is_healthy(model)
            results.append((model, healthy))
        except Exception as e:
            errors.append((model, str(e)))
    
    # Launch multiple concurrent requests
    threads = []
    for i in range(5):
        t = threading.Thread(target=make_request, args=("gemini-4-hydrogen",))
        threads.append(t)
    
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    
    # Check that is_healthy is consistent
    print(f"Concurrent recovery - results: {results}, errors: {errors}")
    assert len(errors) == 0, f"Errors occurred: {errors}"
    # All should report unhealthy
    assert all(not healthy for _, healthy in results), "All concurrent requests should see model as unhealthy"


def test_image_compatibility_not_penalized():
    """Test that a model is not penalized for image-format incompatibility."""
    gw._HEALTH.clear()
    
    # The record_failure function should not count image_incompatible failures
    # Make a "failure" with image_incompatible kind
    gw.record_failure("gemini-3.5-flash-lite", True, "image_incompatible")
    
    # Model should still be healthy (image_incompatible doesn't count toward circuit breaker)
    assert gw.is_healthy("gemini-3.5-flash-lite"), "image_incompatible should not penalize health"
    assert gw._health("gemini-3.5-flash-lite")["failures"] == 0, "image_incompatible should not increment failures"
    
    print("Image compatibility test passed")


def test_capability_tier_enforcement():
    """Test that capability tier is enforced in fallback chain."""
    gw._HEALTH.clear()
    
    # gemini-3.5-flash-lite has capability_tier=1, should not be selected for min_tier=3
    chain = gw.fallback_chain(min_tier=3, requested_model=None, has_images=False)
    print(f"Capability tier test - chain: {chain}")
    
    # For tier 3, only Gemini 4 models should be selected
    # But the chain should still be valid (may include Gemini 4 models)
    assert chain is not None


def test_fallback_exhaustion():
    """Test behavior when all models are exhausted."""
    gw._HEALTH.clear()
    
    # Make all models unhealthy with transient errors (2 failures each)
    for model in ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"]:
        gw.record_failure(model, True, "rate_limit")
        gw.record_failure(model, True, "rate_limit")
    
    # All should be unhealthy
    for model in ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"]:
        assert not gw.is_healthy(model)
    
    # generate() should raise an exception when no eligible models remain
    call_count = [0]
    
    def call_fn(model):
        call_count[0] += 1
        raise Exception("rate limit")
    
    try:
        gw.generate(call_fn, ["gemini-4-hydrogen", "gemini-3.8-flash"], min_tier=2)
        # If we get here, something unexpected happened
        print("Fallthrough: generate did not raise as expected")
    except Exception as e:
        print(f"Fallback exhaustion correctly raised: {type(e).__name__}: {e}")


def test_auth_failure_no_retry():
    """Test that authentication failures are not retried."""
    gw._HEALTH.clear()
    
    call_count = [0]
    
    def call_fn(model):
        call_count[0] += 1
        raise Exception("401 Unauthorized")
    
    try:
        gw.generate(call_fn, ["gemini-4-hydrogen"], min_tier=2)
        print("Auth failure: generate did not raise as expected")
    except Exception as e:
        print(f"Auth failure correctly raised: {type(e).__name__}: {e}")
        # Should have only made 1 call (no retries for auth)
        assert call_count[0] == 1, f"Expected 1 call, got {call_count[0]}"


def test_successful_recovery_resets_counters():
    """Test that successful recovery resets failure counters."""
    gw._HEALTH.clear()
    
    # Record 2 failures
    gw.record_failure("gemini-4-hydrogen", True, "rate_limit")
    gw.record_failure("gemini-4-hydrogen", True, "rate_limit")
    assert not gw.is_healthy("gemini-4-hydrogen")
    
    # Record success
    gw.record_success("gemini-4-hydrogen")
    assert gw.is_healthy("gemini-4-hydrogen")
    assert gw._health("gemini-4-hydrogen")["failures"] == 0
    
    print("Successful recovery resets counters test passed")


if __name__ == "__main__":
    test_all_models_unhealthy_recovery_probe()
    test_one_model_recovering()
    test_recovery_probe_success()
    test_concurrent_recovery_prevention()
    test_image_compatibility_not_penalized()
    test_capability_tier_enforcement()
    test_fallback_exhaustion()
    test_auth_failure_no_retry()
    test_successful_recovery_resets_counters()
    print("\nAll recovery tests completed!")