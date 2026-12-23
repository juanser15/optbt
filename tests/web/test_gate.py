from fastapi import FastAPI
from fastapi.testclient import TestClient

from optbt.web.gate import add_gate


def test_nothing_is_served_without_the_password():
    app = FastAPI(); add_gate(app, "s3cret")
    app.get("/")(lambda: "home"); app.get("/api/x")(lambda: dict(a=1)); app.get("/files/r.pdf")(lambda: "pdf")
    c = TestClient(app)
    assert "Password" in c.get("/").text and c.get("/api/x").status_code == 401 and c.get("/files/r.pdf").status_code == 401
    assert c.post("/login", data=dict(p="no")).status_code == 401 and c.get("/api/x").status_code == 401
    c.cookies.set("optbt", "x"); assert c.get("/api/x").status_code == 401; c.cookies.clear()
    assert c.post("/login", data=dict(p="s3cret")).text == '"home"' and c.get("/api/x").json() == dict(a=1)
    r = TestClient(app).post("/login", data=dict(p="s3cret"), headers={"x-forwarded-proto": "https"}, follow_redirects=False)
    assert "Secure" in r.headers["set-cookie"] and "Partitioned" in r.headers["set-cookie"]
