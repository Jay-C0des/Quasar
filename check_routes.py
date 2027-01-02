import sys
sys.path.insert(0, "D:\\Quasar")
from app import app
print("Current routes:")
for rule in app.url_map.iter_rules():
    print(f"  {rule.rule}")
print()

# Check for specific routes
for rule in app.url_map.iter_rules():
    if rule.rule in ("/", "/sources", "/healthz"):
        print(f"FOUND: {rule.rule}")
'