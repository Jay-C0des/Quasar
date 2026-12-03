import os
os.chdir(r'D:\Development\GEMINI_API')
from app import app, BUILD_ID, RELEASE_ID

print(f'BUILD_ID: {BUILD_ID}')
print(f'RELEASE_ID: {RELEASE_ID}')

with app.test_client() as client:
    resp = client.get('/version')
    data = resp.get_json()
    print(f'/version response: {data}')
    
    # Test healthz
    resp2 = client.get('/healthz')
    print(f'/healthz status: {resp2.status_code}')
    
    # Test sources
    resp3 = client.get('/sources')
    print(f'/sources status: {resp3.status_code}')
    
    # Test cache headers
    resp4 = client.get('/')
    cc = resp4.headers.get('Cache-Control')
    pragma = resp4.headers.get('Pragma')
    expires = resp4.headers.get('Expires')
    print(f'Homepage Cache-Control: {cc}')
    print(f'Homepage Pragma: {pragma}')
    print(f'Homepage Expires: {expires}')
    
    # Test X-Request-ID
    resp5 = client.get('/healthz')
    req_id = resp5.headers.get('X-Request-ID')
    print(f'X-Request-ID present: {req_id is not None}')
    
    # Test /version response includes request_id
    resp6 = client.get('/version')
    data6 = resp6.get_json()
    print(f'/version has request_id: {"request_id" in data6}')
    
    # Test build meta tag in HTML
    html = resp4.get_data(as_text=True)
    print(f'Build meta tag present: {"quasar-build" in html}')
    print(f'Build ID in meta tag: {BUILD_ID in html}')