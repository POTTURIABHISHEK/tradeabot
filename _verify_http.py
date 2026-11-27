import time
import requests

time.sleep(2)
t0 = time.time()
p = requests.get("http://127.0.0.1:8877/api/prices", timeout=10).json()
print(f"/api/prices ({time.time()-t0:.2f}s): live={p.get('live')}, simulated={p.get('simulated')}, count={len(p.get('prices', []))}")

t1 = time.time()
l = requests.get("http://127.0.0.1:8877/api/live", timeout=10).json()
print(f"/api/live   ({time.time()-t1:.2f}s): quote_time={l.get('quote_time')}, live_pnl={l.get('live_pnl')}, positions={len(l.get('positions', []))}")
for pos in l.get("positions", []):
    print(" ", pos)
