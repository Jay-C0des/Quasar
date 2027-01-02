with open('D:\\Quasar\\app.py', 'r', encoding='utf-8', errors='replace') as f:
    c = f.read()
print('has / route:', '@app.route("/")' in c)
print('has home function:', 'def home()' in c)
print('has /sources route:', '@app.route("/sources")' in c)
print('has sources function:', 'def sources()' in c)
print('has /healthz route:', '@app.route("/healthz")' in c)
print('has healthz function:', 'def healthz()' in c)