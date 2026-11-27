import tempfile
import pathlib
from nse_agent.agent import scan

tmp = pathlib.Path(tempfile.mkdtemp()) / "test.sqlite3"
res = scan("market_data", state_db=tmp, universe_file="nse_agent/universe.json")
print("Engine:", res["engine"])
print("Latest:", res["latest_candle"])
print("Mode:", res["market_mode"], "|", res["market_reason"])
print("Plans:", len(res["plans"]), "| Rejected:", len(res["rejected"]))
