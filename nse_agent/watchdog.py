"""Watchdog: checks that the whole paper-trading system is alive, restarts the dashboard if it died, and sends alerts to your phone.

    python -m nse_agent.watchdog run         # one pass (the scheduled task runs this every 5 minutes)
    python -m nse_agent.watchdog status      # show every check now, send nothing
    python -m nse_agent.watchdog test        # send a test alert through every channel
    python -m nse_agent.watchdog simulate X  # show exactly what would be sent if check X failed (X = internet / dashboard / recorder ...), send nothing

What it checks (times are IST; "trading day" = a weekday that is not a market holiday):
  internet      can this PC reach the internet (it cannot alert while offline, so it records when the outage started and tells you when it is back)
  dashboard     the local dashboard answers (07:30-20:30). If not, it is restarted (max 3 times a day) and you are told.
  kotak         the dashboard is connected to Kotak (08:00-15:35, trading days)
  recorder      the gap recorder wrote a fresh heartbeat in the last 3 minutes, and its quotes are moving (09:20-15:30, trading days)
  report mail   today's report email was sent (after 15:55)
  evening jobs  today's NSE file was downloaded, and the strangle and swing paper accounts processed today (after 20:15)
  news call     the morning news call exists (after 09:00)
  power         the laptop is not running low on battery, memory or disk
  sleep         this check itself did not run for 15+ minutes (the PC was asleep or off) - you are told when it wakes
Alerts go to (1) email, which your Gmail app pushes to the phone, and (2) ntfy push if output/watchdog_config.json has an "ntfy_topic".
A problem is sent once, repeated every 60 minutes while it lasts, and a "RESOLVED" note is sent when it clears.

IF THE PC ITSELF IS OFF, ASLEEP OR OFFLINE it cannot send anything. For that the watchdog also sends a "dead-man's switch" heartbeat to an outside service
(healthchecks.io, free). Two heartbeat checks are supported (URLs stored in output/watchdog_config.json as "hc_alive" and "hc_trading"):
  hc_alive    pinged on every pass when the internet works. If pings stop (PC off, asleep, no network) the service alerts your phone after its grace time.
  hc_trading  pinged only while the system is really trading (dashboard up, Kotak connected, recorder updating); a failure is reported straight away with "/fail".
Set them with:  python -m nse_agent.watchdog set-hc alive <ping url>   |   python -m nse_agent.watchdog set-hc trading <ping url>

GMAIL-ONLY ALTERNATIVE (no outside service): set "hb_email": true in output/watchdog_config.json and the watchdog emails a short heartbeat ("ABHI-HB") about every
10 minutes while it is healthy. A free Google Apps Script in the receiving Gmail account (see tools/gmail_deadman.gs) runs on Google's servers every 5 minutes,
and emails you if the heartbeats stop (PC off, asleep, offline) or report a trading failure. Enable it with:  python -m nse_agent.watchdog set-gmail on
"""
from __future__ import annotations

import ctypes
import json
import os
import shutil
import smtplib
import ssl
import subprocess
import sys
import time
import urllib.request
from datetime import date, datetime, time as dtime, timedelta
from email.message import EmailMessage
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "output"
STATE = OUT / "watchdog_state.json"
CONFIG = OUT / "watchdog_config.json"
LOG = OUT / "watchdog.log"
DASH = "http://127.0.0.1:8877"
REPEAT_MIN = 60
DEFAULT_TO = "abhishekpotturi139@gmail.com"


# ------------------------------------------------------------------ small helpers
def now() -> datetime:
    return datetime.now()


def log(text: str) -> None:
    OUT.mkdir(exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(f"{now():%Y-%m-%d %H:%M:%S} {text}\n")


def load(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def between(a: str, b: str) -> bool:
    t = now().time()
    ha, ma = map(int, a.split(":"))
    hb, mb = map(int, b.split(":"))
    return dtime(ha, ma) <= t <= dtime(hb, mb)


def is_trading_day(d: date | None = None) -> bool:
    d = d or date.today()
    if d.weekday() >= 5:
        return False
    hol = ROOT / "market_data" / "bhav" / "holidays.txt"
    if hol.exists() and d.isoformat() in set(hol.read_text().split()):
        return False
    return True


def market_closed_today() -> bool:
    """True when the recorder saw every price frozen (a holiday the NSE calendar file does not know yet)."""
    try:
        sys.path.insert(0, str(ROOT))
        from nse_agent import daily_report as R
        return R.market_closed(date.today())
    except Exception:
        return False


def get(url: str, timeout: float = 6.0):
    hdrs = {"User-Agent": "abhi-watchdog"}
    if url.startswith(DASH):
        tok = (os.environ.get("NSE_AGENT_AUTH_TOKEN") or os.environ.get("NSE_AGENT_PASSWORD") or "").strip()
        if not tok:
            try:
                from . import secret_store
                tok = (secret_store.load_auth_secret() or "").strip()
            except Exception:
                tok = ""
        if tok:
            hdrs["X-Auth-Token"] = tok
    return urllib.request.urlopen(urllib.request.Request(url, headers=hdrs), timeout=timeout)


def power_status() -> dict:
    """Return basic system health metrics.  Uses Windows APIs on Windows;
    reads /proc/meminfo on Linux (AWS / Docker)."""
    free_disk_gb = round(shutil.disk_usage(str(ROOT)).free / 1e9, 1)
    if os.name == "nt":
        class SPS(ctypes.Structure):
            _fields_ = [("ac", ctypes.c_ubyte), ("flag", ctypes.c_ubyte), ("pct", ctypes.c_ubyte),
                        ("saver", ctypes.c_ubyte), ("life", ctypes.c_ulong), ("full", ctypes.c_ulong)]
        class MEM(ctypes.Structure):
            _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("tphys", ctypes.c_ulonglong),
                        ("aphys", ctypes.c_ulonglong), ("tpage", ctypes.c_ulonglong), ("apage", ctypes.c_ulonglong),
                        ("tvirt", ctypes.c_ulonglong), ("avirt", ctypes.c_ulonglong), ("ext", ctypes.c_ulonglong)]
        s = SPS()
        ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(s))
        m = MEM()
        m.len = ctypes.sizeof(MEM)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return {"on_ac": s.ac == 1, "battery_pct": None if s.pct == 255 else int(s.pct),
                "free_mb": int(m.aphys / 1048576), "free_disk_gb": free_disk_gb}
    # Linux / macOS (Docker / AWS): read /proc/meminfo
    try:
        mem_info: dict[str, int] = {}
        with open("/proc/meminfo") as _f:
            for _line in _f:
                _parts = _line.split()
                if len(_parts) >= 2:
                    mem_info[_parts[0].rstrip(":")] = int(_parts[1])
        free_mb = (mem_info.get("MemAvailable") or mem_info.get("MemFree") or 0) // 1024
    except Exception:
        free_mb = -1
    return {"on_ac": True, "battery_pct": None, "free_mb": free_mb, "free_disk_gb": free_disk_gb}


# ------------------------------------------------------------------ notification channels
def send_email(subject: str, text: str) -> str:
    pw = os.environ.get("GMAIL_APP_PASSWORD", "").replace(" ", "")
    frm = os.environ.get("ABHI_MAIL_FROM", "")
    if not pw or not frm:
        return "email not sent (GMAIL_APP_PASSWORD / ABHI_MAIL_FROM not available to this process)"
    to = load(CONFIG, {}).get("to") or os.environ.get("ABHI_MAIL_TO") or DEFAULT_TO
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, f"ABHI Watchdog <{frm}>", to
    msg["X-Priority"] = "1"
    msg.set_content(text)
    ctx = ssl.create_default_context()
    try:
        try:
            with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ctx, timeout=30) as s:
                s.login(frm, pw)
                s.send_message(msg)
        except (smtplib.SMTPServerDisconnected, OSError):
            with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as s:
                s.starttls(context=ctx)
                s.login(frm, pw)
                s.send_message(msg)
        return f"email sent to {to}"
    except Exception as exc:
        return f"email FAILED: {type(exc).__name__}: {str(exc)[:80]}"


def send_ntfy(title: str, text: str, urgent: bool) -> str:
    topic = load(CONFIG, {}).get("ntfy_topic")
    if not topic:
        return "ntfy not configured"
    try:
        req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=text.encode("utf-8"), method="POST",
                                     headers={"Title": title.encode("ascii", "ignore").decode(), "Priority": "high" if urgent else "default", "Tags": "warning" if urgent else "white_check_mark"})
        urllib.request.urlopen(req, timeout=15).read()
        return "ntfy push sent"
    except Exception as exc:
        return f"ntfy FAILED: {type(exc).__name__}: {str(exc)[:60]}"


def ping_hc(kind: str, ok: bool = True, body: str = "", dry: bool = False) -> str | None:
    url = load(CONFIG, {}).get(f"hc_{kind}")
    if not url:
        return None
    if not str(url).startswith("https://hc-ping.com/"):
        return f"hc_{kind}: ignored (the URL must start with https://hc-ping.com/)"
    if dry:
        return f"[dry] would ping {kind} {'ok' if ok else 'FAIL'}"
    try:
        req = urllib.request.Request(url if ok else url.rstrip("/") + "/fail", data=body[:900].encode("utf-8"), method="POST")
        urllib.request.urlopen(req, timeout=10).read()
        return f"heartbeat {kind}: {'ok' if ok else 'FAIL'} sent"
    except Exception as exc:
        return f"heartbeat {kind} failed to send: {type(exc).__name__}"


def send_heartbeat_email(trading_ok: bool, detail: str, st: dict, dry: bool = False) -> str | None:
    """Gmail-only dead-man's switch: one tiny email about every 10 minutes. A Google Apps Script on the receiving account watches for them."""
    if not load(CONFIG, {}).get("hb_email"):
        return None
    last = st.get("last_hb")
    if last and (now() - datetime.fromisoformat(last)).total_seconds() < 9 * 60:
        return None
    if dry:
        return "[dry] would send the Gmail heartbeat"
    pw, frm = os.environ.get("GMAIL_APP_PASSWORD", "").replace(" ", ""), os.environ.get("ABHI_MAIL_FROM", "")
    if not pw or not frm:
        return "gmail heartbeat not sent (no mail credentials in this process)"
    to = load(CONFIG, {}).get("to") or os.environ.get("ABHI_MAIL_TO") or DEFAULT_TO
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = f"ABHI-HB {now():%H:%M}", f"ABHI Watchdog <{frm}>", to      # a different subject each time: each heartbeat is its own conversation, so old ones can be deleted
    msg.set_content(f"time={now():%Y-%m-%d %H:%M:%S}\nstatus={'TRADING_OK' if trading_ok else 'TRADING_FAIL'}\ndetail={detail[:300]}")
    try:
        with smtplib.SMTP_SSL("smtp.gmail.com", 465, context=ssl.create_default_context(), timeout=30) as s_:
            s_.login(frm, pw)
            s_.send_message(msg)
        st["last_hb"] = now().isoformat(timespec="seconds")
        return "gmail heartbeat sent"
    except Exception as exc:
        return f"gmail heartbeat FAILED: {type(exc).__name__}"


def notify(title: str, text: str, urgent: bool = True, dry: bool = False) -> list[str]:
    if dry:
        return [f"[dry] would send: {title} | {text}"]
    res = [send_email(f"[ABHI {'ALERT' if urgent else 'OK'}] {title}", text), send_ntfy(title, text, urgent)]
    log(f"NOTIFY {title}: {res}")
    return res


# ------------------------------------------------------------------ checks: each returns (ok, message)
def chk_internet():
    for url in ("https://www.google.com/generate_204", "https://nsearchives.nseindia.com", "https://ntfy.sh"):
        try:
            get(url, 6)
            return True, "internet reachable"
        except Exception:
            continue
    return False, "this PC cannot reach the internet"


def chk_dashboard():
    if not between("07:30", "20:30"):
        return True, "outside watch hours"
    try:
        d = json.loads(get(DASH + "/api/kotak/status", 5).read())
        return True, f"dashboard up (kotak connected: {d.get('connected')})"
    except Exception as exc:
        return False, f"the dashboard is not answering ({type(exc).__name__})"


def chk_kotak():
    if not (is_trading_day() and between("08:00", "15:35")):
        return True, "outside watch hours"
    try:
        d = json.loads(get(DASH + "/api/kotak/status", 5).read())
    except Exception:
        return True, "dashboard check handles this"
    return (bool(d.get("connected")), "Kotak connected" if d.get("connected") else "the dashboard is NOT connected to Kotak (saved key rejected or no network?)")


def chk_recorder():
    if not (is_trading_day() and between("09:20", "15:30")) or market_closed_today():
        return True, "outside watch hours or market closed"
    hb = OUT / "live" / "recorder_status.txt"
    if not hb.exists():
        return False, "the recorder has no heartbeat file"
    age = time.time() - hb.stat().st_mtime
    txt = hb.read_text(errors="ignore")
    if age > 180:
        return False, f"the recorder has not updated for {int(age // 60)} min (last: {txt[:70]})"
    if str(date.today()) not in txt:
        return False, f"the recorder is stuck on another day ({txt[:70]})"
    q = OUT / "live" / f"{date.today():%Y%m%d}_quotes.csv"
    if q.exists() and time.time() - q.stat().st_mtime > 180:
        return False, "the recorder's quotes file stopped growing"
    return True, "recorder updating"


def chk_report_mail():
    if not (is_trading_day() and now().time() >= dtime(15, 55)):
        return True, "not due yet"
    logf = OUT / "daily_report.log"
    want = f"{date.today():%d %b %Y}"
    ok = logf.exists() and any(want in ln and "emailed" in ln for ln in logf.read_text(errors="ignore").splitlines()[-30:])
    return ok, "today's report email was sent" if ok else "today's report email has NOT been sent (15:45 task)"


def chk_evening():
    if not (is_trading_day() and now().time() >= dtime(20, 15)) or market_closed_today():
        return True, "not due yet"
    problems = []
    raw = ROOT / "market_data" / "bhav" / "raw" / f"{date.today():%Y%m%d}.csv"
    if not raw.exists():
        problems.append("today's NSE price file was not downloaded")
    for nm, f in (("strangle account", OUT / "strangle_paper.json"), ("swing account", OUT / "swing_paper.json")):
        st = load(f, {})
        ld = str(st.get("last_day") or "").replace("-", "")
        if ld < f"{date.today():%Y%m%d}":
            problems.append(f"the {nm} has not processed today (last day {st.get('last_day')})")
    return (not problems), ("evening jobs done" if not problems else "; ".join(problems))


def chk_news():
    if not (is_trading_day() and now().time() >= dtime(9, 0)):
        return True, "not due yet"
    f = OUT / "news" / "calls.csv"
    ok = f.exists() and str(date.today()) in f.read_text(errors="ignore")
    return ok, "morning news call exists" if ok else "no morning news call was made today (08:45 task)"


def chk_power():
    p = power_status()
    bad = []
    if not p["on_ac"] and (p["battery_pct"] is not None and p["battery_pct"] < 40):
        bad.append(f"running on BATTERY at {p['battery_pct']}%, plug in the charger")
    if p["free_mb"] < 150:
        bad.append(f"only {p['free_mb']} MB memory free (the dashboard may be stopped)")
    if p["free_disk_gb"] < 2:
        bad.append(f"only {p['free_disk_gb']} GB disk free")
    return (not bad), ("; ".join(bad) if bad else f"power ok (AC {p['on_ac']}, battery {p['battery_pct']}%, free memory {p['free_mb']} MB, disk {p['free_disk_gb']} GB)")


EXPECTED_TASKS = ["ABHI Daily Report Email", "ABHI Dashboard and Gap Recorder", "ABHI Evening Prep", "ABHI Investor Check", "ABHI News Collect Early", "ABHI News Collect Night",
                  "ABHI News Collect Weekend Noon", "ABHI News Evening Score", "ABHI News Morning Call", "ABHI Stock News Scan", "ABHI Strangle Paper", "ABHI Swing Paper",
                  "ABHI Watchdog", "ABHI Shutdown Notice", "ABHI Sleep Notice", "NSE Agent - Daily Data Fetch"]


def chk_tasks():
    """Every scheduled task the system depends on must exist and be enabled (someone switching one off is reported)."""
    import csv
    import io
    try:
        r = subprocess.run(["schtasks", "/Query", "/FO", "CSV", "/NH"], capture_output=True, text=True, timeout=30, creationflags=0x08000000)
        status = {}
        for row in csv.reader(io.StringIO(r.stdout)):
            if len(row) >= 3:
                status[row[0].lstrip(chr(92))] = row[2]
    except Exception as exc:
        return True, f"could not read the task list ({type(exc).__name__})"
    missing = [t for t in EXPECTED_TASKS if t not in status]
    disabled = [t for t in EXPECTED_TASKS if status.get(t, "").lower() == "disabled"]
    bad = []
    if missing:
        bad.append("DELETED: " + ", ".join(missing))
    if disabled:
        bad.append("DISABLED: " + ", ".join(disabled))
    return (not bad), ("; ".join(bad) if bad else f"all {len(EXPECTED_TASKS)} scheduled tasks present and enabled")


CHECKS = {"internet": chk_internet, "dashboard": chk_dashboard, "kotak": chk_kotak, "recorder": chk_recorder, "report_mail": chk_report_mail,
          "evening_jobs": chk_evening, "news_call": chk_news, "power": chk_power, "tasks": chk_tasks}
TITLES = {"internet": "Internet is down", "dashboard": "Dashboard is not running", "kotak": "Kotak is disconnected", "recorder": "Gap recorder is not updating",
          "report_mail": "Daily report email missing", "evening_jobs": "Evening jobs did not finish", "news_call": "Morning news call missing", "power": "Power / memory problem", "tasks": "A scheduled task was disabled or deleted"}


# ------------------------------------------------------------------ self-healing
def restart_dashboard(state: dict, dry: bool) -> str:
    today = str(date.today())
    n = state.setdefault("restarts", {}).get(today, 0)
    if n >= 3:
        return "not restarted (already restarted 3 times today)"
    if dry:
        return "[dry] would restart the dashboard"
    state["restarts"] = {today: n + 1}
    py = Path(sys.executable)
    pyw = py.with_name("pythonw.exe")
    subprocess.Popen([str(pyw if pyw.exists() else py), "-u", "-m", "nse_agent.webapp", "--port", "8877"], cwd=str(ROOT),
                     stdout=open(OUT / "dashboard.log", "a"), stderr=open(OUT / "dashboard.err", "a"), creationflags=0x08000000)
    time.sleep(12)
    try:
        d = json.loads(get(DASH + "/api/kotak/status", 6).read())
        return f"dashboard restarted (attempt {n + 1}); Kotak connected: {d.get('connected')}"
    except Exception:
        return f"dashboard restart attempt {n + 1} did not come up"


# ------------------------------------------------------------------ the pass
def run_pass(dry: bool = False, only: list[str] | None = None, force_fail: str | None = None) -> list[str]:
    st = load(STATE, {"alerts": {}, "offline_since": None, "last_run": None})
    out = []
    t = now()
    # sleep / off detection
    if st.get("last_run"):
        gap = (t - datetime.fromisoformat(st["last_run"])).total_seconds() / 60
        if gap > 15 and not dry:
            out += notify("PC was asleep or off", f"The watchdog did not run from {st['last_run'][11:16]} to {t:%H:%M} ({int(gap)} min). While it was asleep nothing was recorded. "
                                                   f"Check the charger and the lid/sleep settings.", urgent=True)
    # internet first: when it is down nothing can be sent
    ok_i, msg_i = chk_internet() if force_fail != "internet" else (False, "this PC cannot reach the internet (simulated)")
    if not ok_i:
        if not st.get("offline_since"):
            st["offline_since"] = t.isoformat(timespec="seconds")
            log("internet DOWN")
        out.append(f"internet DOWN since {st['offline_since'][11:16]} (cannot send alerts until it is back)")
        if not dry:
            st["last_run"] = t.isoformat(timespec="seconds")
            STATE.write_text(json.dumps(st, indent=1), encoding="utf-8")
        else:
            out += notify("Internet is back (example)", "Example of the message you get when the internet returns.", True, dry=True)
        return out
    r = ping_hc("alive", True, f"alive {t:%H:%M}", dry)
    if r:
        out.append(r)
    if st.get("offline_since") and not dry:
        a = datetime.fromisoformat(st["offline_since"])
        out += notify("Internet is back", f"The internet was down from {a:%H:%M} to {t:%H:%M} ({int((t - a).total_seconds() // 60)} min). The recorder may have missed data in that time.", urgent=True)
        st["offline_since"] = None
    results = {}
    for key, fn in CHECKS.items():
        if key == "internet" or (only and key not in only):
            continue
        ok, msg = fn()
        if force_fail == key:
            ok, msg = False, f"{msg} (SIMULATED FAILURE)"
        results[key] = (ok, msg)
        extra = ""
        if key == "dashboard" and not ok:
            extra = " | " + restart_dashboard(st, dry)
        act = st["alerts"].get(key)
        if not ok:
            if act is None or (t - datetime.fromisoformat(act["last_sent"])).total_seconds() > REPEAT_MIN * 60:
                since = act["since"] if act else t.isoformat(timespec="seconds")
                body = f"{msg}{extra}\nTime: {t:%d %b %H:%M}" + (f"\nProblem since {since[11:16]}" if act else "")
                out += notify(TITLES[key], body, True, dry)
                if not dry:
                    st["alerts"][key] = {"since": since, "last_sent": t.isoformat(timespec="seconds")}
            else:
                out.append(f"{key}: still failing (alert already sent): {msg}")
        else:
            out.append(f"{key}: ok - {msg}")
            if act is not None:
                out += notify(f"RESOLVED: {TITLES[key]}", f"{msg}\nWas a problem since {act['since'][11:16]}; fine again at {t:%H:%M}.", False, dry)
                if not dry:
                    st["alerts"].pop(key, None)
    if is_trading_day() and not only and force_fail is None:
        from . import watchdog_digest as D
        for nm in D.WINDOWS:
            if D.due(nm, st, t):
                title, body, all_ok = D.build(nm, results)
                out += notify(title, body, urgent=not all_ok, dry=dry)
                if not dry:
                    D.mark(nm, st, t)
    trading_msgs = [m for k, (ok_, m) in results.items() if not ok_ and k in ("dashboard", "kotak", "recorder")]
    r = ping_hc("trading", not trading_msgs, "; ".join(trading_msgs) or f"trading ok {t:%H:%M}", dry)
    if r:
        out.append(r)
    r = send_heartbeat_email(not trading_msgs, "; ".join(trading_msgs) or "all good", st, dry)
    if r:
        out.append(r)
    if not dry:
        st["last_run"] = t.isoformat(timespec="seconds")
        STATE.write_text(json.dumps(st, indent=1), encoding="utf-8")
    return out


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        for ln in run_pass():
            log(ln)
        return 0
    if cmd == "status":
        for ln in run_pass(dry=True):
            print(ln)
        print("power:", power_status())
        return 0
    if cmd == "set-hc" and len(sys.argv) >= 4 and sys.argv[2] in ("alive", "trading"):
        url = sys.argv[3].strip()
        if not url.startswith("https://hc-ping.com/"):
            print("The URL must be the 'ping URL' from healthchecks.io (starts with https://hc-ping.com/).")
            return 2
        cfg = load(CONFIG, {})
        cfg[f"hc_{sys.argv[2]}"] = url
        CONFIG.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        print(f"saved {sys.argv[2]} heartbeat. First ping:", ping_hc(sys.argv[2], True, "set up"))
        return 0
    if cmd == "notice" and len(sys.argv) >= 3:
        # run by Windows the moment a shutdown / restart / sleep begins: tell the phone straight away
        kind = sys.argv[2]
        what = {"shutdown": "is SHUTTING DOWN or RESTARTING", "sleep": "is going to SLEEP", "test": "(test) would announce a shutdown"}.get(kind, kind)
        title = {"shutdown": "PC is shutting down", "sleep": "PC is going to sleep", "test": "TEST: PC shutdown notice"}.get(kind, "PC event")
        body = f"The trading PC {what} at {now():%d %b %H:%M:%S}. The dashboard, Kotak connection and gap recorder stop until it is switched on again; nothing is recorded meanwhile."
        print(send_email(f"[ABHI ALERT] {title}", body))
        log(f"NOTICE {kind}")
        return 0
    if cmd == "digest" and len(sys.argv) >= 3:
        from . import watchdog_digest as D
        res = {k: fn() for k, fn in CHECKS.items() if k != "internet"}
        title, body, ok = D.build(sys.argv[2], res)
        print(("[ABHI OK] " if ok else "[ABHI CHECK] ") + title)
        print(body)
        if len(sys.argv) > 3 and sys.argv[3] == "send":
            print(notify(title, body, urgent=not ok))
        return 0
    if cmd == "set-gmail" and len(sys.argv) >= 3:
        cfg = load(CONFIG, {})
        cfg["hb_email"] = sys.argv[2].lower() in ("on", "true", "1", "yes")
        CONFIG.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
        print("Gmail heartbeat is now", "ON" if cfg["hb_email"] else "OFF")
        return 0
    if cmd == "test":
        for r in notify("Test alert", f"This is a test from the ABHI watchdog at {now():%H:%M}. If you can read this on your phone, alerts work.", urgent=False):
            print(r)
        return 0
    if cmd == "simulate":
        what = sys.argv[2] if len(sys.argv) > 2 else "dashboard"
        for ln in run_pass(dry=True, force_fail=what):
            print(ln)
        return 0
    print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
