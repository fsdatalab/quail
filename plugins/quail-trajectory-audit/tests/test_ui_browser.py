"""Headless Chrome CDP E2E and performance verification for the hardcoded UI."""

from __future__ import annotations

import asyncio
import json
import shutil
import socket
import subprocess
import tempfile
import threading
import time
import urllib.request
from pathlib import Path

import pytest
import websockets
from quail_audit.bundle import build_dashboard_bundle, make_http_server
from quail_audit.planted import generate_planted_warehouse
from quail_audit.storage.iceberg import IcebergTraceWarehouse


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


async def _cdp_call(ws, msg_id: int, method: str, params: dict | None = None) -> dict:
    payload: dict = {"id": msg_id, "method": method}
    if params is not None:
        payload["params"] = params
    await ws.send(json.dumps(payload))
    while True:
        raw = await asyncio.wait_for(ws.recv(), timeout=15.0)
        message = json.loads(raw)
        if message.get("id") == msg_id:
            if "error" in message:
                raise RuntimeError(f"CDP error on {method}: {message['error']}")
            return message.get("result", {})


async def _eval_js(ws, msg_id: int, expression: str):
    res = await _cdp_call(
        ws,
        msg_id,
        "Runtime.evaluate",
        {"expression": expression, "returnByValue": True, "awaitPromise": True},
    )
    if "exceptionDetails" in res:
        raise AssertionError(f"JS exception: {res['exceptionDetails']}")
    return res.get("result", {}).get("value")


async def _run_browser_checks(url: str, debug_port: int) -> dict:
    deadline = time.perf_counter() + 10.0
    ws_url = None
    while time.perf_counter() < deadline:
        try:
            with urllib.request.urlopen(
                f"http://127.0.0.1:{debug_port}/json", timeout=1.0
            ) as resp:
                targets = json.loads(resp.read().decode("utf-8"))
                for target in targets:
                    if target.get("type") == "page" and target.get(
                        "webSocketDebuggerUrl"
                    ):
                        ws_url = target["webSocketDebuggerUrl"]
                        break
            if ws_url:
                break
        except Exception:
            await asyncio.sleep(0.1)
    if not ws_url:
        raise RuntimeError("Headless Chrome debug target did not become ready")

    exceptions: list[str] = []
    console_errors: list[str] = []

    async with websockets.connect(ws_url, max_size=8 * 1024 * 1024) as ws:
        seq = 1
        await _cdp_call(ws, seq, "Page.enable")
        seq += 1
        await _cdp_call(ws, seq, "Runtime.enable")
        seq += 1

        t0 = time.perf_counter()
        await _cdp_call(ws, seq, "Page.navigate", {"url": url})
        seq += 1

        ready = False
        for _ in range(80):
            seq += 1
            text = await _eval_js(
                ws, seq, "document.body ? document.body.innerText : ''"
            )
            if "RL Trajectory Audit" in str(text) and "Resolve Rate" in str(text):
                ready = True
                break
            await asyncio.sleep(0.05)
        tti_ms = (time.perf_counter() - t0) * 1000.0
        assert ready, f"Dashboard UI did not render within timeout: {str(text)[:300]!r}"

        seq += 1
        summary = await _eval_js(
            ws,
            seq,
            """(() => {
                const body = document.body.innerText;
                const canvases = document.querySelectorAll('canvas').length;
                const tabs = Array.from(document.querySelectorAll('header .tab-strip .tab-btn')).map(b => b.textContent.trim());
                return {
                    hasPlateauBanner: Boolean(document.querySelector('[data-testid="plateau-alert-banner"]')) || body.includes('Plateau'),
                    hasInterventionCard: Boolean(document.querySelector('[data-testid="intervention-delta-card"]')) || body.includes('Matched-Task'),
                    hasCostBar: Boolean(document.querySelector('[data-testid="query-cost-bar"]')) || body.includes('cache'),
                    canvasCount: canvases,
                    tabs,
                };
            })()""",
        )

        seq += 1
        await _eval_js(
            ws,
            seq,
            """(() => {
                const btn = Array.from(document.querySelectorAll('header .tab-btn'))
                    .find(b => b.textContent.trim().toLowerCase().includes('triage'));
                if (btn) btn.click();
            })()""",
        )
        await asyncio.sleep(0.1)

        t_open = time.perf_counter()
        seq += 1
        opened = await _eval_js(
            ws,
            seq,
            """(async () => {
                const row = document.querySelector('tbody tr');
                if (!row) return false;
                row.click();
                for (let i = 0; i < 40; i++) {
                    if (document.querySelector('[data-testid="trajectory-viewer"]') && document.querySelector('[data-step]')) {
                        return true;
                    }
                    await new Promise(r => setTimeout(r, 25));
                }
                return false;
            })()""",
        )
        open_ms = (time.perf_counter() - t_open) * 1000.0

        seq += 1
        await _eval_js(
            ws,
            seq,
            """(async () => {
                const closeBtn = Array.from(document.querySelectorAll('button'))
                    .find(b => b.textContent.trim().startsWith('Close'));
                if (closeBtn) closeBtn.click();
                await new Promise(r => setTimeout(r, 80));
                const btn = Array.from(document.querySelectorAll('header .tab-btn'))
                    .find(b => b.textContent.trim().toLowerCase().includes('evaluate'));
                if (btn) btn.click();
                await new Promise(r => setTimeout(r, 150));
                const confirmBtn = Array.from(document.querySelectorAll('button'))
                    .find(b => b.textContent.trim().toLowerCase().includes('agree (true positive)'));
                if (confirmBtn) confirmBtn.click();
                await new Promise(r => setTimeout(r, 200));
            })()""",
        )

        return {
            "tti_ms": round(tti_ms, 2),
            "trace_open_ms": round(open_ms, 2),
            "opened_viewer": bool(opened),
            "summary": summary,
            "exceptions": exceptions,
            "console_errors": console_errors,
        }


def test_dashboard_ui_renders_and_interacts_in_headless_chrome(tmp_path: Path) -> None:
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    ui_dist = Path(__file__).resolve().parents[1] / "ui" / "dist"
    if not chrome or not (ui_dist / "index.html").exists():
        pytest.skip("google-chrome or built ui/dist unavailable")

    with IcebergTraceWarehouse(tmp_path / "wh") as wh:
        generate_planted_warehouse(wh, num_trajectories=200, seed=11)
        bundle_dir = tmp_path / "bundle"
        build_dashboard_bundle(wh, bundle_dir, allow_heuristic_fallback=True)
        port = _free_port()
        debug_port = _free_port()
        server = make_http_server(wh, bundle_dir, host="127.0.0.1", port=port)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        user_data_dir = tempfile.mkdtemp(prefix="quail-chrome-")
        proc = subprocess.Popen(
            [
                chrome,
                "--headless=new",
                "--no-sandbox",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                f"--remote-debugging-port={debug_port}",
                f"--user-data-dir={user_data_dir}",
                "about:blank",
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        try:
            result = asyncio.run(
                _run_browser_checks(f"http://127.0.0.1:{port}/", debug_port)
            )
            assert result["summary"]["hasPlateauBanner"]
            assert result["summary"]["hasInterventionCard"]
            assert result["summary"]["hasCostBar"]
            assert result["summary"]["canvasCount"] >= 4
            assert len(result["summary"]["tabs"]) == 5
            assert result["opened_viewer"]
            assert result["tti_ms"] < 3000.0
            assert result["trace_open_ms"] < 1500.0
            labels = wh.kv.list_human_labels()
            assert len(labels) >= 1
            print(
                f"Headless Chrome E2E: TTI={result['tti_ms']}ms, "
                f"trace_open={result['trace_open_ms']}ms, "
                f"canvases={result['summary']['canvasCount']}, "
                f"persisted_labels={len(labels)}"
            )
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
            shutil.rmtree(user_data_dir, ignore_errors=True)
            server.shutdown()
            server.server_close()
            thread.join(timeout=3)
