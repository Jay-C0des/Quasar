import sys
sys.path.insert(0, '.')
import ai_gateway as gw

# Verify the issue: fallback_chain can return unhealthy models
gw._HEALTH.clear()

# Make gemini-4-hydrogen unhealthy
gw.record_failure('gemini-4-hydrogen', True, 'rate_limit')
print(f'After 1 failure: is_healthy= {gw.is_healthy("gemini-4-hydrogen")}')

# Make it unhealthy twice (threshold=2)
gw.record_failure('gemini-4-hydrogen', True, 'rate_limit')
print(f'After 2 failures: is_healthy= {gw.is_healthy("gemini-4-hydrogen")}')

# Test fallback_chain with all models unhealthy
chain = gw.fallback_chain(min_tier=2, requested_model=None, has_images=False)
print(f'fallback_chain min_tier=2 with unhealthy models: {chain}')

# Test with healthy models only
gw._HEALTH.clear()
chain2 = gw.fallback_chain(min_tier=2, requested_model=None, has_images=False)
print(f'fallback_chain min_tier=2 with healthy models: {chain2}')

# Now test generate() with the same scenario
print()
print('--- Testing generate() behavior ---')

# Simulate generate with unhealthy models
def call_fn(model):
    if model == 'gemini-4-hydrogen':
        raise Exception('rate limit')
    return 'ok'

gw._HEALTH.clear()
gw.MAX_ATTEMPTS = 3
res, used = gw.generate(call_fn, ['gemini-4-hydrogen', 'gemini-3.8-flash'], min_tier=2)
print(f'generate result: {res}, used model: {used}')
