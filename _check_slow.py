import time
from nse_agent import console_data as C

for name, fn in [
    ("intraday", C.intraday),
    ("swing", C.swing),
    ("lots", C.lots),
    ("blend", C.blend_summary),
    ("live", lambda: C.live(60_000)),
]:
    t0 = time.time()
    try:
        r = fn()
        print(f"{name:10s}: {time.time()-t0:.2f}s")
    except Exception as e:
        print(f"{name:10s}: ERR {e} ({time.time()-t0:.2f}s)")
