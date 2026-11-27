"""Security regression tests for nse_agent.webapp and secret handling."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from nse_agent import webapp


@pytest.fixture()
def live_server(tmp_path, monkeypatch):
    from nse_agent import secret_store
    monkeypatch.setattr(webapp, "ROOT", tmp_path)
    monkeypatch.setattr(webapp, "DATA_DIR", tmp_path / "market_data")
    monkeypatch.setattr(webapp, "UNIVERSE_FILE", tmp_path / "universe.json")
    monkeypatch.setattr(webapp, "DB_FILE", tmp_path / "state.sqlite3")
    monkeypatch.setattr(secret_store, "AUTH_SECRET_FILE", tmp_path / ".auth_secret.dat")
    (tmp_path / "market_data").mkdir(parents=True, exist_ok=True)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), webapp.Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", tmp_path
    srv.shutdown()
    srv.server_close()


def _req(url: str, method: str = "GET", data: bytes | None = None, headers: dict | None = None):
    req = urllib.request.Request(url, data=data, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as err:
        return err.code, dict(err.headers), err.read()


def test_security_headers_present_on_html_and_json(live_server):
    base, _ = live_server
    st_html, hdr_html, _ = _req(f"{base}/")
    assert st_html == 200
    assert hdr_html.get("X-Content-Type-Options") == "nosniff"
    assert hdr_html.get("X-Frame-Options") == "DENY"
    assert hdr_html.get("Referrer-Policy") == "no-referrer"

    st_json, hdr_json, _ = _req(f"{base}/api/kotak/status")
    assert st_json == 200
    assert hdr_json.get("X-Content-Type-Options") == "nosniff"
    assert hdr_json.get("X-Frame-Options") == "DENY"
    assert hdr_json.get("Cache-Control") == "no-store"


def test_post_rejects_foreign_origin_and_host_spoof(live_server):
    base, _ = live_server
    for bad_origin in [
        "https://evil.example",
        "http://localhost.evil.com",
        "http://127.0.0.1.evil.com:8877",
        "http://localhost:8877@evil.com",
    ]:
        st, _, body = _req(
            f"{base}/api/universe",
            method="POST",
            data=b"{}",
            headers={"Content-Type": "application/json", "Origin": bad_origin},
        )
        assert st == 403, f"Expected 403 for Origin={bad_origin}, got {st}: {body}"

    st, _, _ = _req(
        f"{base}/api/universe",
        method="POST",
        data=b"{}",
        headers={"Content-Type": "application/json", "Host": "evil.example:8877"},
    )
    assert st == 403


def test_post_rejects_negative_and_oversized_content_length(live_server):
    base, _ = live_server
    st, _, body = _req(
        f"{base}/api/universe",
        method="POST",
        data=b"{}",
        headers={"Content-Type": "application/json", "Content-Length": "-5"},
    )
    assert st == 400
    assert b"Invalid Content-Length" in body

    st2, _, body2 = _req(
        f"{base}/api/universe",
        method="POST",
        data=b"{}",
        headers={"Content-Type": "application/json", "Content-Length": str(webapp.MAX_UPLOAD_BYTES + 1)},
    )
    assert st2 == 400
    assert b"Invalid Content-Length" in body2


def test_upload_blocks_path_traversal_and_disallowed_extensions(live_server):
    base, tmp_path = live_server
    boundary = "----TestBoundary123"
    payload = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="../../evil.py"\r\n'
        f"Content-Type: text/plain\r\n\r\n"
        f"print('pwned')\r\n"
        f"--{boundary}--\r\n"
    ).encode()
    st, _, raw = _req(
        f"{base}/api/upload",
        method="POST",
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert st == 200
    resp = json.loads(raw.decode())
    assert resp["saved"] == []
    assert any("only .csv, news.json, and universe.json are accepted" in p for p in resp["problems"])
    assert not (tmp_path / "evil.py").exists()
    assert not (tmp_path.parent / "evil.py").exists()


def test_upload_rejects_invalid_csv_and_traversal_csv_name(live_server):
    base, tmp_path = live_server
    boundary = "----TestBoundary456"
    payload = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="../../../escape.csv"\r\n'
        f"Content-Type: text/csv\r\n\r\n"
        f"not,valid,ohlcv\r\n1,2,3\r\n"
        f"--{boundary}--\r\n"
    ).encode()
    st, _, raw = _req(
        f"{base}/api/upload",
        method="POST",
        data=payload,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    assert st == 200
    resp = json.loads(raw.decode())
    assert resp["saved"] == []
    assert len(resp["problems"]) == 1
    assert not (tmp_path / "escape.csv").exists()


def test_no_hardcoded_secrets_or_wildcard_bind_in_webapp():
    src = Path(webapp.__file__).read_text(encoding="utf-8")
    assert 'ThreadingHTTPServer(("127.0.0.1"' in src
    assert '0.0.0.0' not in src
    assert 'shell=True' not in src
    assert 'Access-Control-Allow-Origin: *' not in src


def test_optional_auth_token_enforced_when_set(live_server, monkeypatch):
    base, _ = live_server
    monkeypatch.setenv("NSE_AGENT_AUTH_TOKEN", "deploy-secret-token-123")
    st_no, _, _ = _req(f"{base}/api/kotak/status")
    assert st_no == 401
    st_bad, _, _ = _req(f"{base}/api/kotak/status", headers={"Authorization": "Bearer wrong"})
    assert st_bad == 401
    st_ok, _, _ = _req(f"{base}/api/kotak/status", headers={"Authorization": "Bearer deploy-secret-token-123"})
    assert st_ok == 200
    st_post_no, _, _ = _req(f"{base}/api/universe", method="POST", data=b"{}", headers={"Content-Type": "application/json"})
    assert st_post_no == 401
    st_post_ok, _, _ = _req(
        f"{base}/api/universe",
        method="POST",
        data=b"{}",
        headers={"Content-Type": "application/json", "X-Auth-Token": "deploy-secret-token-123"},
    )
    assert st_post_ok == 200


def test_in_memory_live_quotes_fast_path(monkeypatch):
    from datetime import date
    from nse_agent import kotak_recorder as KR
    with KR._LATEST_LOCK:
        KR.LATEST_DAY = date.today()
        KR.LATEST_QUOTES["NIFTYBEES"] = {"cur": 285.5, "prev": 284.0, "open": 284.2, "high": 286.0, "low": 283.9, "vol": 12345}
    try:
        q = webapp._live_kotak_quotes()
        assert "NIFTYBEES" in q and q["NIFTYBEES"]["cur"] == 285.5
    finally:
        with KR._LATEST_LOCK:
            KR.LATEST_QUOTES.clear()
            KR.LATEST_DAY = None


def test_opaque_session_login_logout_and_rate_limit(live_server, monkeypatch):
    base, _ = live_server
    monkeypatch.setenv("NSE_AGENT_AUTH_TOKEN", "my-deploy-secret")
    webapp._LOGIN_FAILS.clear()
    webapp._SESSIONS.clear()

    # 1. Unauthenticated GET / redirects to /login
    class _NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None
    opener = urllib.request.build_opener(_NoRedirect)
    with pytest.raises(urllib.error.HTTPError) as exc:
        opener.open(f"{base}/", timeout=5)
    assert exc.value.code == 302
    assert exc.value.headers.get("Location") == "/login"

    # 2. Login page renders
    st_login, _, body_login = _req(f"{base}/login")
    assert st_login == 200 and b"Sign In" in body_login

    # 3. Wrong password -> 401, then 429 on 6th attempt
    for i in range(5):
        st_bad, _, _ = _req(f"{base}/api/auth/login", method="POST", data=b'{"token":"bad"}', headers={"Content-Type": "application/json"})
        assert st_bad == 401
    st_rate, _, _ = _req(f"{base}/api/auth/login", method="POST", data=b'{"token":"my-deploy-secret"}', headers={"Content-Type": "application/json"})
    assert st_rate == 429

    # 4. Valid login after clearing rate-limit window mints opaque session cookie
    webapp._LOGIN_FAILS.clear()
    st_ok, hdr_ok, _ = _req(f"{base}/api/auth/login", method="POST", data=b'{"token":"my-deploy-secret"}', headers={"Content-Type": "application/json"})
    assert st_ok == 200
    cookie = hdr_ok.get("Set-Cookie", "")
    assert "nse_session=" in cookie and "HttpOnly" in cookie and "SameSite=Strict" in cookie
    sid = cookie.split("nse_session=", 1)[1].split(";", 1)[0]
    assert sid and sid != "my-deploy-secret"

    # 5. Opaque session cookie grants access to HTML & API, and supports custom deployed Host with matching Origin
    st_home, _, _ = _req(f"{base}/", headers={"Cookie": f"nse_session={sid}"})
    assert st_home == 200
    st_api, _, _ = _req(
        f"{base}/api/universe",
        method="POST",
        data=b"{}",
        headers={"Content-Type": "application/json", "Cookie": f"nse_session={sid}", "Host": "trade.example.com", "Origin": "https://trade.example.com"},
    )
    assert st_api == 200
    st_csrf, _, _ = _req(
        f"{base}/api/universe",
        method="POST",
        data=b"{}",
        headers={"Content-Type": "application/json", "Cookie": f"nse_session={sid}", "Host": "trade.example.com", "Origin": "https://evil.com"},
    )
    assert st_csrf == 403

    # 6. Logout invalidates opaque session token
    st_out, _, _ = _req(f"{base}/api/auth/logout", method="POST", data=b"{}", headers={"Cookie": f"nse_session={sid}"})
    assert st_out == 200
    st_after, _, _ = _req(f"{base}/api/kotak/status", headers={"Cookie": f"nse_session={sid}"})
    assert st_after == 401


def test_ui_lock_setup_status_and_disable(live_server, tmp_path, monkeypatch):
    from nse_agent import secret_store
    base, _ = live_server
    monkeypatch.delenv("NSE_AGENT_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("NSE_AGENT_PASSWORD", raising=False)
    monkeypatch.setattr(secret_store, "AUTH_SECRET_FILE", tmp_path / ".auth_secret.dat")
    webapp._SESSIONS.clear()

    # Initially unlocked
    st0, _, raw0 = _req(f"{base}/api/auth/status")
    assert st0 == 200 and json.loads(raw0)["locked"] is False

    # Reject short password
    st_short, _, _ = _req(f"{base}/api/auth/setup", method="POST", data=b'{"password":"123"}', headers={"Content-Type": "application/json"})
    assert st_short == 400

    # Set lock password -> returns opaque cookie & locks dashboard
    st_set, hdr_set, raw_set = _req(f"{base}/api/auth/setup", method="POST", data=b'{"password":"strong-pw-99"}', headers={"Content-Type": "application/json"})
    assert st_set == 200 and json.loads(raw_set)["locked"] is True
    sid = hdr_set.get("Set-Cookie", "").split("nse_session=", 1)[1].split(";", 1)[0]
    assert sid

    # Unauthenticated request now blocked, authenticated works
    assert _req(f"{base}/api/kotak/status")[0] == 401
    assert _req(f"{base}/api/kotak/status", headers={"Cookie": f"nse_session={sid}"})[0] == 200

    # Disable lock
    st_dis, _, raw_dis = _req(f"{base}/api/auth/disable", method="POST", data=b"{}", headers={"Cookie": f"nse_session={sid}"})
    assert st_dis == 200 and json.loads(raw_dis)["locked"] is False


def test_capital_allocation_roundtrip(live_server, tmp_path, monkeypatch):
    from nse_agent import console_data
    base, _ = live_server
    monkeypatch.delenv("NSE_AGENT_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("NSE_AGENT_PASSWORD", raising=False)
    monkeypatch.setattr(console_data, "CAPITAL_FILE", tmp_path / "capital_config.json")

    st0, _, raw0 = _req(f"{base}/api/capital")
    assert st0 == 200 and json.loads(raw0)["longterm_capital"] == 5000

    payload = json.dumps({"intraday_capital": 150000, "intraday_lev": 2.0, "fo_enabled": False, "longterm_capital": 5000}).encode()
    st1, _, raw1 = _req(f"{base}/api/capital", method="POST", data=payload, headers={"Content-Type": "application/json"})
    assert st1 == 200
    saved = json.loads(raw1)
    assert saved["intraday_capital"] == 150000 and saved["intraday_lev"] == 2.0 and saved["fo_enabled"] is False


def test_full_security_headers_and_refresh_token_rotation(live_server, monkeypatch):
    base, _ = live_server
    monkeypatch.setenv("NSE_AGENT_AUTH_TOKEN", "rotate-secret-123")
    webapp._LOGIN_FAILS.clear()
    webapp._SESSIONS.clear()
    webapp._REFRESH_TOKENS.clear()

    # Check CSP, Permissions-Policy, COOP, CORP, and HSTS on HTTPS proxy
    st_h, hdr_h, _ = _req(f"{base}/login", headers={"X-Forwarded-Proto": "https"})
    assert st_h == 200
    assert "frame-ancestors 'none'" in hdr_h.get("Content-Security-Policy", "")
    assert hdr_h.get("Permissions-Policy") == "camera=(), microphone=(), geolocation=(), payment=()"
    assert hdr_h.get("Cross-Origin-Opener-Policy") == "same-origin"
    assert hdr_h.get("Cross-Origin-Resource-Policy") == "same-origin"
    assert "max-age=31536000" in hdr_h.get("Strict-Transport-Security", "")

    # Login mints both opaque access + refresh cookies
    req = urllib.request.Request(f"{base}/api/auth/login", data=b'{"token":"rotate-secret-123"}', method="POST", headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=5) as resp:
        cookies = resp.headers.get_all("Set-Cookie") or []
    s_ck = next(c for c in cookies if c.startswith("nse_session="))
    r_ck = next(c for c in cookies if c.startswith("nse_refresh="))
    sid1 = s_ck.split("nse_session=", 1)[1].split(";", 1)[0]
    rtok1 = r_ck.split("nse_refresh=", 1)[1].split(";", 1)[0]
    assert sid1 and rtok1 and sid1 != rtok1

    # Rotate refresh token -> new pair issued
    req_rf = urllib.request.Request(f"{base}/api/auth/refresh", data=b"{}", method="POST", headers={"Content-Type": "application/json", "Cookie": f"nse_refresh={rtok1}"})
    with urllib.request.urlopen(req_rf, timeout=5) as resp2:
        assert resp2.status == 200
        cookies2 = resp2.headers.get_all("Set-Cookie") or []
    rtok2 = next(c for c in cookies2 if c.startswith("nse_refresh=")).split("nse_refresh=", 1)[1].split(";", 1)[0]
    assert rtok2 and rtok2 != rtok1

    # Replaying old refresh token fails with 401
    st_replay, _, _ = _req(f"{base}/api/auth/refresh", method="POST", data=b"{}", headers={"Content-Type": "application/json", "Cookie": f"nse_refresh={rtok1}"})
    assert st_replay == 401


def test_funds_add_withdraw_and_convert_all_to_cash(live_server, tmp_path, monkeypatch):
    from nse_agent import console_data
    base, _ = live_server
    monkeypatch.delenv("NSE_AGENT_AUTH_TOKEN", raising=False)
    monkeypatch.delenv("NSE_AGENT_PASSWORD", raising=False)
    monkeypatch.setattr(console_data, "CAPITAL_FILE", tmp_path / "capital_config.json")

    # Add 20,000 to intraday (60,000 -> 80,000)
    st1, _, r1 = _req(f"{base}/api/capital/adjust", method="POST", data=b'{"segment":"intraday","action":"add","amount":20000,"note":"topup"}', headers={"Content-Type": "application/json"})
    assert st1 == 200 and json.loads(r1)["intraday_capital"] == 80000

    # Withdraw 15,000 from intraday (80,000 -> 65,000)
    st2, _, r2 = _req(f"{base}/api/capital/adjust", method="POST", data=b'{"segment":"intraday","action":"withdraw","amount":15000,"note":"profit"}', headers={"Content-Type": "application/json"})
    assert st2 == 200 and json.loads(r2)["intraday_capital"] == 65000

    # Reject over-withdrawal
    st_over, _, _ = _req(f"{base}/api/capital/adjust", method="POST", data=b'{"segment":"intraday","action":"withdraw","amount":999999}', headers={"Content-Type": "application/json"})
    assert st_over == 400

    # Convert all to cash
    st3, _, r3 = _req(f"{base}/api/capital/adjust", method="POST", data=b'{"segment":"all","action":"to_cash"}', headers={"Content-Type": "application/json"})
    d3 = json.loads(r3)
    assert st3 == 200 and d3["intraday_capital"] == 0 and d3["fo_capital"] == 0 and d3["intraday_enabled"] is False and d3["fo_enabled"] is False

