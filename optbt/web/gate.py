"""One shared password for the whole site, for when it runs on an internet address. On only when OPTBT_PASSWORD is set."""
import hashlib
import hmac
from urllib.parse import parse_qs

PAGE = """<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>optbt</title>
<body style="font:16px system-ui;margin:0;display:grid;place-items:center;min-height:100vh;background:#f6f7f9;color:#16202e"><form method="post" action="/login" style="background:#fff;border:1px solid #e2e6eb;border-radius:10px;padding:26px;width:min(320px,90vw)">
<h1 style="font-size:20px;margin:0 0 14px">Options backtester</h1><label for="p">Password</label><input id="p" name="p" type="password" autofocus required autocomplete="current-password" style="width:100%;box-sizing:border-box;font:inherit;padding:10px;margin:6px 0 12px;border:1px solid #c9d0d8;border-radius:6px">
<button style="font:inherit;width:100%;padding:11px;border:0;border-radius:6px;background:#257de0;color:#fff">Enter</button><p style="color:#b42318;margin:12px 0 0">MSG</p></form>"""


def add_gate(app, password: str):
    from fastapi import Request
    from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
    key = hmac.new(password.encode(), b"optbt-session", hashlib.sha256).hexdigest()

    @app.middleware("http")
    async def gate(req: Request, nxt):
        if req.url.path == "/login" and req.method == "POST":
            p = parse_qs((await req.body())[:2000].decode("utf-8", "replace")).get("p", [""])[0]
            if not hmac.compare_digest(p.strip().encode(), password.encode()):
                return HTMLResponse(PAGE.replace("MSG", "That password is not right."), 401)
            r = RedirectResponse("/", 303)
            https = req.headers.get("x-forwarded-proto", req.url.scheme).split(",")[0] == "https"
            r.headers["set-cookie"] = f"optbt={key}; Path=/; Max-Age=2592000; HttpOnly; " + ("Secure; SameSite=None; Partitioned" if https else "SameSite=Lax")   # None: Replit shows the page in a frame
            return r
        if hmac.compare_digest(req.cookies.get("optbt", ""), key):
            return await nxt(req)
        return JSONResponse(dict(error="log in first"), 401) if req.url.path.startswith("/api") else HTMLResponse(PAGE.replace("MSG", ""), 200 if req.url.path == "/" else 401)
