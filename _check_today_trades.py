from pathlib import Path
from nse_agent import console_data as C
from nse_agent import strangle_paper as SP

hb = Path("output/live/recorder_status.txt")
print("Recorder status:", hb.read_text().strip() if hb.exists() else "no heartbeat")
L = C.live(60_000)
print("Recorder age (s):", L.get("recorder_age_s"))
print("Quote time:", L.get("quote_time"))
print("Gappers today:", L.get("gappers"))
print("Paper Positions today:", L.get("positions"))
print("Skipped today:", L.get("skipped"))
print("Live PnL today:", L.get("live_pnl"))

s2 = SP.load_state(SP.STATE_V2)
s3 = SP.load_state(SP.STATE_V3)
print("Options V2 open:", s2.get("open"))
print("Options V3 open:", s3.get("open"))
