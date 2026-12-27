"""Tests for wheel-first `ray update`, `install.sh`, and `install.ps1` with SHA-256 verification."""
from __future__ import annotations

import base64
import builtins
import hashlib
import http.server
import json
import os
import shutil
import subprocess
import sys
import threading
import zipfile
from pathlib import Path
from types import SimpleNamespace

import pytest

from freehand import RAY_VERSION, cli, net
from freehand.gateway import service as gw_service

REPO_ROOT = Path(__file__).resolve().parents[1]
INSTALL_SH = REPO_ROOT / "install.sh"
INSTALL_PS1 = REPO_ROOT / "install.ps1"


def _next_version(offset: int = 1) -> str:
    parts = [int(p) for p in RAY_VERSION.split(".")]
    parts[-1] += offset
    return ".".join(str(p) for p in parts)


def _block_tomllib(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__

    def fake_import(name, globals=None, locals=None, fromlist=(), level=0):  # noqa: A002
        if name == "tomllib":
            raise ImportError("simulated Python 3.10 without tomllib")
        return real_import(name, globals, locals, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", fake_import)


def _build_test_wheel(whl_path: Path, version: str, *, marker: str = "ok") -> str:
    dist_info = f"freehand_ai-{version}.dist-info"
    files = {
        "freehand/__init__.py": f"__version__ = '0.1.6'\nRAY_VERSION = {version!r}\nMARKER = {marker!r}\n".encode(),
        f"{dist_info}/METADATA": f"Metadata-Version: 2.1\nName: freehand-ai\nVersion: {version}\n".encode(),
        f"{dist_info}/WHEEL": b"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    records: list[str] = []
    with zipfile.ZipFile(whl_path, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
            records.append(f"{name},sha256={digest},{len(data)}")
        records.append(f"{dist_info}/RECORD,,")
        zf.writestr(f"{dist_info}/RECORD", "\n".join(records) + "\n")
    return hashlib.sha256(whl_path.read_bytes()).hexdigest()


def _setup_fake_uv_tool(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    receipt_text: str,
) -> tuple[Path, Path]:
    import freehand

    root = tmp_path / "uv-tool"
    pkg = root / "lib" / "python3.12" / "site-packages" / "freehand" / "__init__.py"
    pkg.parent.mkdir(parents=True)
    pkg.write_text("", encoding="utf-8")
    (root / "uv-receipt.toml").write_text(receipt_text, encoding="utf-8")
    monkeypatch.setattr(freehand, "__file__", str(pkg))
    monkeypatch.setattr(sys, "prefix", str(root))
    monkeypatch.setattr(sys, "platform", "darwin")
    return root, pkg


class _ReleaseServer:
    def __init__(
        self,
        *,
        repo: str = "22-ai-00/ray",
        latest_tag: str = "v0.2.29",
        wheel_bytes: bytes = b"",
        sums_text: str = "",
        redirect_mode: str = "redirect",
        wheel_status: int = 200,
        sums_status: int = 200,
    ) -> None:
        self.repo = repo
        self.latest_tag = latest_tag
        self.wheel_bytes = wheel_bytes
        self.sums_text = sums_text
        self.redirect_mode = redirect_mode
        self.wheel_status = wheel_status
        self.sums_status = sums_status
        self.requests: list[str] = []
        self._httpd: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> str:
        srv = self
        ver = self.latest_tag.lstrip("v")
        wheel_name = f"freehand_ai-{ver}-py3-none-any.whl"

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                srv.requests.append(self.path)
                if self.path == f"/{srv.repo}/releases/latest":
                    if srv.redirect_mode == "redirect":
                        self.send_response(302)
                        self.send_header("Location", f"/{srv.repo}/releases/tag/{srv.latest_tag}")
                        self.end_headers()
                        return
                    if srv.redirect_mode == "bad_location":
                        self.send_response(302)
                        self.send_header("Location", f"/{srv.repo}/releases")
                        self.end_headers()
                        return
                    self.send_response(503)
                    self.end_headers()
                    return
                if self.path == f"/repos/{srv.repo}/releases/latest":
                    payload = json.dumps({
                        "tag_name": srv.latest_tag,
                        "html_url": f"{srv.base_url}/{srv.repo}/releases/tag/{srv.latest_tag}",
                    }).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                if self.path == f"/{srv.repo}/releases/download/{srv.latest_tag}/{wheel_name}":
                    if srv.wheel_status != 200:
                        self.send_response(srv.wheel_status)
                        self.end_headers()
                        return
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.send_header("Content-Length", str(len(srv.wheel_bytes)))
                    self.end_headers()
                    self.wfile.write(srv.wheel_bytes)
                    return
                if self.path == f"/{srv.repo}/releases/download/{srv.latest_tag}/SHA256SUMS.txt":
                    if srv.sums_status != 200:
                        self.send_response(srv.sums_status)
                        self.end_headers()
                        return
                    raw = srv.sums_text.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=utf-8")
                    self.send_header("Content-Length", str(len(raw)))
                    self.end_headers()
                    self.wfile.write(raw)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, _fmt: str, *_args) -> None:
                return

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self._httpd.server_port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self.base_url

    def close(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()


def test_fixed_path_wheel_receipt_upgrades_with_sha256_and_no_cache(tmp_path, monkeypatch, capsys):
    next_ver = _next_version()
    next_tag = f"v{next_ver}"
    wheel_name = f"freehand_ai-{next_ver}-py3-none-any.whl"
    whl = tmp_path / "build" / wheel_name
    whl.parent.mkdir()
    digest = _build_test_wheel(whl, next_ver)
    sums = f"{digest}  {wheel_name}\n"

    srv = _ReleaseServer(latest_tag=next_tag, wheel_bytes=whl.read_bytes(), sums_text=sums)
    base = srv.start()
    try:
        _setup_fake_uv_tool(
            tmp_path,
            monkeypatch,
            '[tool]\nrequirements = [{ name = "freehand-ai", extras = ["all"], '
            f'path = "/opt/ray/freehand_ai-{RAY_VERSION}-py3-none-any.whl" }}]\n'
            'python = ">=3.11"\n',
        )
        monkeypatch.setattr(cli, "UPDATE_GITHUB_BASE", base)
        monkeypatch.setattr(cli, "UPDATE_API_BASE", base)
        monkeypatch.delenv("RAY_GITHUB_REPO", raising=False)
        monkeypatch.delenv("FREEHAND_UPDATE_REPO", raising=False)
        monkeypatch.delenv("RAY_GITHUB_BASE_URL", raising=False)
        monkeypatch.delenv("RAY_GITHUB_API_BASE", raising=False)

        monkeypatch.setattr(
            cli.shutil,
            "which",
            lambda name: "/usr/bin/uv" if name == "uv" else None,
        )
        recorded_cmds: list[list[str]] = []
        installed_wheel_paths: list[Path] = []

        def fake_call(cmd, **_kwargs):
            recorded_cmds.append(list(cmd))
            if cmd and cmd[0] == "uv":
                spec = cmd[-1]
                raw_path = spec.split("[", 1)[0]
                installed_wheel_paths.append(Path(raw_path))
                assert Path(raw_path).is_file()
            return 0

        monkeypatch.setattr(cli.subprocess, "call", fake_call)
        monkeypatch.setattr(cli, "_verify_installed_version", lambda ver, **kw: ver)

        rc = cli.main(["update"])
        assert rc == 0
        out = capsys.readouterr().out
        assert f"Updated Ray to {next_tag}" in out
        assert "method: wheel" in out
        assert len(recorded_cmds) == 1
        cmd = recorded_cmds[0]
        assert cmd[:8] == ["uv", "tool", "install", "--force", "--reinstall", "--no-cache", "--python", ">=3.11"]
        assert "upgrade" not in cmd
        assert "git" not in " ".join(cmd)
        assert cmd[-1].endswith(f"{wheel_name}[all]")
        assert not any("/repos/" in p for p in srv.requests)
        # Temp download directory must be cleaned up after completion.
        assert not installed_wheel_paths[0].parent.exists()
    finally:
        srv.close()


def test_update_post_install_version_mismatch_fails(tmp_path, monkeypatch, capsys):
    next_ver = _next_version()
    next_tag = f"v{next_ver}"
    wheel_name = f"freehand_ai-{next_ver}-py3-none-any.whl"
    whl = tmp_path / wheel_name
    digest = _build_test_wheel(whl, next_ver)
    srv = _ReleaseServer(
        latest_tag=next_tag,
        wheel_bytes=whl.read_bytes(),
        sums_text=f"{digest}  {wheel_name}\n",
    )
    base = srv.start()
    try:
        _setup_fake_uv_tool(
            tmp_path,
            monkeypatch,
            '[tool]\nrequirements = [{ name = "freehand-ai", path = "/opt/old.whl" }]\n',
        )
        monkeypatch.setattr(cli, "UPDATE_GITHUB_BASE", base)
        monkeypatch.setattr(cli, "UPDATE_API_BASE", base)
        monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
        monkeypatch.setattr(cli.subprocess, "call", lambda cmd, **kw: 0)
        monkeypatch.setattr(
            cli.subprocess,
            "run",
            lambda cmd, **kw: (
                SimpleNamespace(returncode=0, stdout=str(tmp_path / "bin"), stderr="")
                if "dir" in cmd
                else SimpleNamespace(returncode=0, stdout=f"ray {RAY_VERSION} (freehand 0.1.6)\n", stderr="")
            ),
        )
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        ray_bin = bin_dir / "ray"
        ray_bin.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        ray_bin.chmod(0o755)

        rc = cli.main(["update"])
        assert rc == 1
        err = capsys.readouterr().err
        assert "mismatch" in err.lower()
        assert next_ver in err and RAY_VERSION in err
    finally:
        srv.close()


def test_sha256_mismatch_and_missing_entry_abort_before_install(tmp_path, monkeypatch, capsys):
    next_ver = _next_version()
    next_tag = f"v{next_ver}"
    wheel_name = f"freehand_ai-{next_ver}-py3-none-any.whl"
    whl = tmp_path / wheel_name
    _build_test_wheel(whl, next_ver)
    bad_sums = ("0" * 64) + f"  {wheel_name}\n"
    missing_sums = ("a" * 64) + "  other-file.whl\n"
    real_mkdtemp = cli.tempfile.mkdtemp

    for label, sums_text, sums_status, expected_msg in (
        ("mismatch", bad_sums, 200, "SHA-256 mismatch"),
        ("missing_entry", missing_sums, 200, "Missing SHA-256 entry"),
        ("missing_file", "", 404, "SHA256SUMS.txt"),
    ):
        srv = _ReleaseServer(
            latest_tag=next_tag,
            wheel_bytes=whl.read_bytes(),
            sums_text=sums_text,
            sums_status=sums_status,
        )
        base = srv.start()
        try:
            _setup_fake_uv_tool(
                tmp_path / label,
                monkeypatch,
                '[tool]\nrequirements = [{ name = "freehand-ai", path = "/opt/old.whl" }]\n',
            )
            monkeypatch.setattr(cli, "UPDATE_GITHUB_BASE", base)
            monkeypatch.setattr(cli, "UPDATE_API_BASE", base)
            monkeypatch.setattr(
                cli.subprocess,
                "call",
                lambda *a, **kw: (_ for _ in ()).throw(AssertionError("uv must not run on bad checksum")),
            )
            created_dirs: list[Path] = []

            def track_mkdtemp(**kw):
                d = Path(real_mkdtemp(**kw))
                created_dirs.append(d)
                return str(d)

            monkeypatch.setattr(cli.tempfile, "mkdtemp", track_mkdtemp)
            rc = cli.main(["update"])
            assert rc == 1
            err = capsys.readouterr().err
            assert expected_msg in err
            assert created_dirs and not created_dirs[0].exists()
        finally:
            srv.close()


def test_up_to_date_noop_vs_force_and_version_flag(tmp_path, monkeypatch, capsys):
    ver = RAY_VERSION
    whl = tmp_path / f"freehand_ai-{ver}-py3-none-any.whl"
    digest = _build_test_wheel(whl, ver)
    srv = _ReleaseServer(
        latest_tag=f"v{ver}",
        wheel_bytes=whl.read_bytes(),
        sums_text=f"{digest}  freehand_ai-{ver}-py3-none-any.whl\n",
    )
    base = srv.start()
    try:
        _setup_fake_uv_tool(
            tmp_path,
            monkeypatch,
            '[tool]\nrequirements = [{ name = "freehand-ai", path = "/opt/current.whl" }]\n',
        )
        monkeypatch.setattr(cli, "UPDATE_GITHUB_BASE", base)
        monkeypatch.setattr(cli, "UPDATE_API_BASE", base)
        calls: list[list[str]] = []
        monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
        monkeypatch.setattr(cli.subprocess, "call", lambda cmd, **kw: (calls.append(list(cmd)) or 0))
        monkeypatch.setattr(cli, "_verify_installed_version", lambda v, **kw: v)

        # Up to date: no download, no install.
        rc = cli.main(["update"])
        assert rc == 0
        assert "already up to date" in capsys.readouterr().out.lower()
        assert calls == []
        assert not any("/download/" in p for p in srv.requests)

        # --force reinstalls even at the same version (accepts X.Y.Z without leading v).
        rc_force = cli.main(["update", "--version", ver, "--force"])
        assert rc_force == 0
        assert len(calls) == 1
        assert "--no-cache" in calls[0]
        assert f"Updated Ray to v{ver}" in capsys.readouterr().out

        # Invalid --version fails with exit 2.
        rc_bad = cli.main(["update", "--version", "bad/tag"])
        assert rc_bad == 2
        assert "Invalid release version tag" in capsys.readouterr().err
    finally:
        srv.close()


def test_check_and_check_json_api_fallback_and_repo_override(tmp_path, monkeypatch, capsys):
    next_ver = _next_version(2)
    next_tag = f"v{next_ver}"
    srv = _ReleaseServer(repo="example-org/custom-ray", latest_tag=next_tag, redirect_mode="bad_location")
    base = srv.start()
    try:
        _setup_fake_uv_tool(
            tmp_path,
            monkeypatch,
            '[tool]\nrequirements = [{ name = "freehand-ai", path = "/opt/old.whl" }]\n',
        )
        monkeypatch.setattr(cli, "UPDATE_GITHUB_BASE", base)
        monkeypatch.setattr(cli, "UPDATE_API_BASE", base)
        monkeypatch.setenv("RAY_GITHUB_REPO", "example-org/custom-ray")
        monkeypatch.setattr(
            cli.subprocess,
            "call",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("--check must not install")),
        )

        rc = cli.main(["update", "--check", "--json"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert payload["current"] == RAY_VERSION
        assert payload["latest"] == next_ver
        assert payload["tag"] == next_tag
        assert payload["update_available"] is True
        assert payload["release_url"] == f"{base}/example-org/custom-ray/releases/tag/{next_tag}"
        assert payload["repo"] == "example-org/custom-ray"
        assert any("/example-org/custom-ray/releases/latest" in p for p in srv.requests)
        assert any("/repos/example-org/custom-ray/releases/latest" in p for p in srv.requests)
        assert not any("/download/" in p for p in srv.requests)

        # FREEHAND_UPDATE_REPO fallback works when RAY_GITHUB_REPO is unset.
        monkeypatch.delenv("RAY_GITHUB_REPO", raising=False)
        monkeypatch.setenv("FREEHAND_UPDATE_REPO", "example-org/custom-ray")
        rc_txt = cli.main(["update", "--check"])
        assert rc_txt == 0
        out = capsys.readouterr().out
        assert next_tag in out
        assert "Update available" in out
    finally:
        srv.close()


def test_source_and_editable_guards_skip_network_and_uv(tmp_path, monkeypatch, capsys):
    import freehand

    monkeypatch.setattr(
        cli,
        "_update_http_request",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("network must not be called")),
    )
    monkeypatch.setattr(
        cli.subprocess,
        "call",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("uv must not be called")),
    )

    # 1. Source checkout.
    assert cli.main(["update"]) == 0
    assert "git pull" in capsys.readouterr().out

    # 2. uv-receipt.toml editable install.
    _setup_fake_uv_tool(
        tmp_path / "e1",
        monkeypatch,
        '[tool]\nrequirements = [{ name = "freehand-ai", editable = "/opt/src/ray" }]\n',
    )
    assert cli.main(["update"]) == 0
    assert "git pull" in capsys.readouterr().out

    # 3. direct_url.json editable: true.
    root = tmp_path / "e2"
    site = root / "lib" / "python3.12" / "site-packages"
    pkg = site / "freehand" / "__init__.py"
    dist_info = site / "freehand_ai-0.2.28.dist-info"
    pkg.parent.mkdir(parents=True)
    dist_info.mkdir(parents=True)
    pkg.write_text("", encoding="utf-8")
    (dist_info / "direct_url.json").write_text(
        json.dumps({"url": "file:///opt/src/ray", "dir_info": {"editable": True}}),
        encoding="utf-8",
    )
    monkeypatch.setattr(freehand, "__file__", str(pkg))
    monkeypatch.setattr(sys, "prefix", str(root))
    assert cli.main(["update"]) == 0
    assert "git pull" in capsys.readouterr().out


def test_network_error_fails_nonzero_with_proxy_hint_and_cidr_no_proxy(tmp_path, monkeypatch, capsys):
    _setup_fake_uv_tool(
        tmp_path,
        monkeypatch,
        '[tool]\nrequirements = [{ name = "freehand-ai", path = "/opt/old.whl" }]\n',
    )
    monkeypatch.setattr(cli, "UPDATE_GITHUB_BASE", "https://192.0.2.10")
    monkeypatch.setattr(cli, "UPDATE_API_BASE", "https://192.0.2.10")

    def boom_req(*_a, **_kw):
        raise cli._UpdateNetworkError(
            cli._proxy_error_hint("Request failed for https://192.0.2.10/releases/latest", "connection reset")
        )

    monkeypatch.setattr(cli, "_update_http_request", boom_req)
    rc = cli.main(["update"])
    assert rc == 1
    captured = capsys.readouterr()
    assert "HTTP_PROXY" in captured.err
    assert "HTTPS_PROXY" in captured.err
    assert "ALL_PROXY" in captured.err
    assert "NO_PROXY" in captured.err
    assert "up to date" not in captured.out.lower()
    assert "nothing to upgrade" not in (captured.out + captured.err).lower()

    # CIDR NO_PROXY bypass works through net.should_bypass_proxy.
    monkeypatch.setenv("NO_PROXY", "192.0.2.0/24")
    monkeypatch.setenv("no_proxy", "")
    assert net.should_bypass_proxy("https://192.0.2.10/releases/latest") is True
    assert net.should_bypass_proxy("https://example.com/releases/latest") is False


def test_wheel_404_git_fallback_and_missing_git_failure(tmp_path, monkeypatch, capsys):
    next_ver = _next_version()
    next_tag = f"v{next_ver}"
    srv = _ReleaseServer(latest_tag=next_tag, wheel_status=404)
    base = srv.start()
    try:
        _setup_fake_uv_tool(
            tmp_path,
            monkeypatch,
            '[tool]\nrequirements = [{ name = "freehand-ai", extras = ["all"], path = "/opt/old.whl" }]\n'
            'python = ">=3.11"\n',
        )
        monkeypatch.setattr(cli, "UPDATE_GITHUB_BASE", base)
        monkeypatch.setattr(cli, "UPDATE_API_BASE", base)
        monkeypatch.setattr(cli, "_verify_installed_version", lambda ver, **kw: ver)

        # Without git: fails clearly, never invokes uv.
        monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
        monkeypatch.setattr(
            cli.subprocess,
            "call",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("uv must not run without git on 404")),
        )
        assert cli.main(["update"]) == 1
        assert "git is not installed" in capsys.readouterr().err

        # With git: falls back to git+...@<next_tag> with --no-cache and preserved --python.
        calls: list[list[str]] = []
        monkeypatch.setattr(
            cli.shutil,
            "which",
            lambda name: f"/usr/bin/{name}" if name in ("uv", "git") else None,
        )
        monkeypatch.setattr(cli.subprocess, "call", lambda cmd, **kw: (calls.append(list(cmd)) or 0))
        assert cli.main(["update"]) == 0
        assert len(calls) == 1
        assert calls[0][:8] == ["uv", "tool", "install", "--force", "--reinstall", "--no-cache", "--python", ">=3.11"]
        assert calls[0][-1] == f"freehand-ai[all] @ git+{base}/22-ai-00/ray.git@{next_tag}"
        assert "method: git_fallback" in capsys.readouterr().out
    finally:
        srv.close()


def test_linux_systemd_safe_update_receives_cleanup_paths_for_detached_wheel(tmp_path, monkeypatch, capsys):
    next_ver = _next_version()
    next_tag = f"v{next_ver}"
    wheel_name = f"freehand_ai-{next_ver}-py3-none-any.whl"
    whl = tmp_path / wheel_name
    digest = _build_test_wheel(whl, next_ver)
    srv = _ReleaseServer(
        latest_tag=next_tag,
        wheel_bytes=whl.read_bytes(),
        sums_text=f"{digest}  {wheel_name}\n",
    )
    base = srv.start()
    try:
        _setup_fake_uv_tool(
            tmp_path,
            monkeypatch,
            '[tool]\nrequirements = [{ name = "freehand-ai", path = "/opt/old.whl" }]\n',
        )
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(cli, "UPDATE_GITHUB_BASE", base)
        monkeypatch.setattr(cli, "UPDATE_API_BASE", base)
        monkeypatch.setattr(
            gw_service,
            "detect_active_systemd_services",
            lambda **kw: [{"unit": "freehand-gateway.service", "scope": "user", "in_same_cgroup": True}],
        )
        seen: dict = {}

        def fake_safe_update(services, cmd, **kwargs):
            seen["cmd"] = list(cmd)
            seen["cleanup_paths"] = list(kwargs.get("cleanup_paths") or [])
            return {
                "managed_by": "systemd",
                "scope": "user",
                "units": ["freehand-gateway.service"],
                "in_same_cgroup": True,
                "detached": True,
                "waited": False,
                "scheduled": True,
                "transient_unit": "freehand-update-wheel.service",
                "delay_s": 3.0,
                "upgrade_cmd": cmd,
                "returncode": 0,
                "stdout": "",
                "stderr": "",
                "journal_cmd": "journalctl --user -u freehand-update-wheel.service",
            }

        monkeypatch.setattr(gw_service, "run_systemd_safe_update", fake_safe_update)
        assert cli.main(["update"]) == 0
        assert "--no-cache" in seen["cmd"]
        assert len(seen["cleanup_paths"]) == 1
        # Detached transient unit owns cleanup, so temp dir must still exist when CLI returns.
        cleanup_dir = Path(seen["cleanup_paths"][0])
        assert cleanup_dir.is_dir()
        shutil.rmtree(cleanup_dir, ignore_errors=True)

        # Confirm _build_systemd_update_script emits a POSIX cleanup trap when cleanup_paths is provided.
        script = gw_service._build_systemd_update_script(
            ctl="/usr/bin/systemctl",
            scope="user",
            units=["freehand-gateway.service"],
            upgrade_cmd=["/usr/bin/uv", "tool", "install", "--no-cache", "/tmp/ray-update-x/w.whl"],
            delay_s=0.0,
            cleanup_paths=["/tmp/ray-update-x"],
        )
        assert script.startswith("trap ") and "rm -rf -- /tmp/ray-update-x" in script and " EXIT" in script
    finally:
        srv.close()


@pytest.mark.parametrize("use_fallback", [False, True])
@pytest.mark.parametrize(
    ("label", "receipt_text", "expected_extras"),
    [
        (
            "git_receipt",
            '[tool]\nrequirements = [{ name = "freehand-ai", extras = ["all"], '
            'git = "https://github.com/22-ai-00/ray.git" }]\npython = ">=3.11"\n',
            "all",
        ),
        (
            "bare_receipt",
            '[tool]\nrequirements = [{ name = "freehand-ai", extras = ["feishu"] }]\npython = ">=3.11"\n',
            "feishu",
        ),
        (
            "wheel_receipt",
            '[tool]\nrequirements = [{ name = "freehand-ai", extras = ["all"], '
            'path = "/opt/ray/old.whl" }]\npython = ">=3.11"\n',
            "all",
        ),
    ],
)
def test_uv_receipts_route_wheel_first_preserving_extras_python_and_spaced_tmpdir(
    tmp_path,
    monkeypatch,
    capsys,
    use_fallback,
    label,
    receipt_text,
    expected_extras,
):
    if use_fallback:
        _block_tomllib(monkeypatch)
    next_ver = _next_version()
    next_tag = f"v{next_ver}"
    wheel_name = f"freehand_ai-{next_ver}-py3-none-any.whl"
    whl = tmp_path / wheel_name
    digest = _build_test_wheel(whl, next_ver)
    srv = _ReleaseServer(
        latest_tag=next_tag,
        wheel_bytes=whl.read_bytes(),
        sums_text=f"{digest}  {wheel_name}\n",
    )
    base = srv.start()
    try:
        sub_tmp = tmp_path / f"{label}-{use_fallback}"
        _setup_fake_uv_tool(sub_tmp, monkeypatch, receipt_text)
        spaced_tmp = sub_tmp / "ray update tmp"
        spaced_tmp.mkdir(parents=True)
        monkeypatch.setenv("TMPDIR", str(spaced_tmp))
        monkeypatch.setattr(cli.tempfile, "tempdir", None)
        monkeypatch.setenv("RAY_GITHUB_BASE_URL", base)
        monkeypatch.setenv("RAY_GITHUB_API_BASE", base)
        monkeypatch.delenv("RAY_GITHUB_REPO", raising=False)
        monkeypatch.delenv("FREEHAND_UPDATE_REPO", raising=False)
        monkeypatch.setattr(cli.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
        calls: list[list[str]] = []
        monkeypatch.setattr(cli.subprocess, "call", lambda cmd, **kw: (calls.append(list(cmd)) or 0))
        monkeypatch.setattr(cli, "_verify_installed_version", lambda ver, **kw: ver)

        rc = cli.main(["update"])
        assert rc == 0
        capsys.readouterr()
        assert len(calls) == 1
        cmd = calls[0]
        assert cmd[:8] == ["uv", "tool", "install", "--force", "--reinstall", "--no-cache", "--python", ">=3.11"]
        assert "upgrade" not in cmd
        assert "git+" not in cmd[-1]
        assert "ray update tmp" in cmd[-1]
        assert cmd[-1].endswith(f"{wheel_name}[{expected_extras}]")
    finally:
        srv.close()


def test_update_command_preserves_python_constraint(tmp_path):
    pkg = tmp_path / "lib" / "python3.12" / "site-packages" / "freehand" / "__init__.py"
    pkg.parent.mkdir(parents=True)
    (tmp_path / "uv-receipt.toml").write_text(
        '[tool]\nrequirements = [{ name = "freehand-ai", extras = ["all"], path = "/opt/old.whl" }]\n'
        'python = ">=3.11"\n',
        encoding="utf-8",
    )
    assert cli.update_command(tmp_path, pkg, wheel_path="/opt/new.whl") == [
        "uv", "tool", "install", "--force", "--reinstall", "--no-cache", "--python", ">=3.11", "/opt/new.whl[all]",
    ]


@pytest.mark.skipif(os.name == "nt", reason="install.sh is for macOS and Linux")
def test_install_sh_syntax_wheel_upgrade_without_git_and_checksum_abort(tmp_path):
    assert subprocess.run(["sh", "-n", str(INSTALL_SH)], check=False).returncode == 0
    assert subprocess.run(["bash", "-n", str(INSTALL_SH)], check=False).returncode == 0

    whl = tmp_path / "freehand_ai-0.2.29-py3-none-any.whl"
    digest = _build_test_wheel(whl, "0.2.29")
    good_sums = f"{digest}  freehand_ai-0.2.29-py3-none-any.whl\n"
    bad_sums = ("f" * 64) + "  freehand_ai-0.2.29-py3-none-any.whl\n"

    # Build a PATH without `git` so wheel-first install is forced to succeed without git.
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    for tool in ("curl", "shasum", "sha256sum", "mktemp", "rm", "tr", "dirname", "pwd", "cat", "sh", "uname", "id"):
        found = shutil.which(tool)
        if found:
            (bin_dir / tool).symlink_to(found)
    uv_log = tmp_path / "uv.log"
    tool_bin = tmp_path / "tool-bin"
    tool_bin.mkdir()
    fake_uv = bin_dir / "uv"
    fake_uv.write_text(
        f"#!/bin/sh\n"
        f'echo "$@" >> "{uv_log}"\n'
        f'[ "$1 $2" = "tool dir" ] && echo "{tool_bin}"\n'
        f"exit 0\n",
        encoding="utf-8",
    )
    fake_uv.chmod(0o755)

    fake_home = tmp_path / "home"
    fake_home.mkdir()
    tmp_root = tmp_path / "tmp-root"
    tmp_root.mkdir()

    # 1. Valid wheel + SHA256SUMS.txt with NO git on PATH.
    srv_ok = _ReleaseServer(latest_tag="v0.2.29", wheel_bytes=whl.read_bytes(), sums_text=good_sums)
    base_ok = srv_ok.start()
    try:
        env = {
            "HOME": str(fake_home),
            "PATH": str(bin_dir),
            "TMPDIR": str(tmp_root),
            "RAY_GITHUB_BASE_URL": base_ok,
            "RAY_GITHUB_API_BASE": base_ok,
            "TERM": "dumb",
        }
        res = subprocess.run(
            ["/bin/sh", str(INSTALL_SH), "--github", "--upgrade", "--no-setup"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, res.stderr
        logged = uv_log.read_text(encoding="utf-8")
        assert "tool install --force --reinstall --no-cache --python >=3.11" in logged
        assert "freehand_ai-0.2.29-py3-none-any.whl[all]" in logged
        # Temp dir must be cleaned up on exit.
        assert list(tmp_root.iterdir()) == []
    finally:
        srv_ok.close()

    # 2. SHA-256 mismatch aborts before calling uv and cleans up temp dir.
    uv_log.unlink()
    srv_bad = _ReleaseServer(latest_tag="v0.2.29", wheel_bytes=whl.read_bytes(), sums_text=bad_sums)
    base_bad = srv_bad.start()
    try:
        env["RAY_GITHUB_BASE_URL"] = base_bad
        env["RAY_GITHUB_API_BASE"] = base_bad
        res_bad = subprocess.run(
            ["/bin/sh", str(INSTALL_SH), "--github", "--upgrade", "--no-setup"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_bad.returncode != 0
        assert "SHA-256 mismatch" in res_bad.stderr
        assert not uv_log.exists()
        assert list(tmp_root.iterdir()) == []
    finally:
        srv_bad.close()

    # 3. Wheel 404 without git fails clearly; with git falls back to git+https.
    srv_404 = _ReleaseServer(latest_tag="v0.2.29", wheel_status=404)
    base_404 = srv_404.start()
    try:
        env["RAY_GITHUB_BASE_URL"] = base_404
        env["RAY_GITHUB_API_BASE"] = base_404
        res_no_git = subprocess.run(
            ["/bin/sh", str(INSTALL_SH), "--github", "--no-setup"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_no_git.returncode != 0
        assert "git is not installed" in res_no_git.stderr
        assert not uv_log.exists()

        fake_git = bin_dir / "git"
        fake_git.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_git.chmod(0o755)
        res_with_git = subprocess.run(
            ["/bin/sh", str(INSTALL_SH), "--github", "--no-setup"],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res_with_git.returncode == 0, res_with_git.stderr
        assert f"git+{base_404}/22-ai-00/ray.git@v0.2.29" in uv_log.read_text(encoding="utf-8")
    finally:
        srv_404.close()


def test_install_ps1_pure_ascii_no_bom_and_wheel_first_tokens():
    raw = INSTALL_PS1.read_bytes()
    assert raw[:3] != b"\xef\xbb\xbf", "install.ps1 must not contain a UTF-8 BOM"
    assert all(byte < 128 for byte in raw), "install.ps1 must remain strictly 7-bit ASCII"
    text = raw.decode("ascii")
    for token in (
        "SHA256SUMS.txt",
        "Get-FileHash",
        "-Algorithm SHA256",
        "--no-cache",
        "AbsoluteUri",
        "RAY_GITHUB_REPO",
        "FREEHAND_UPDATE_REPO",
        "HTTP_PROXY, HTTPS_PROXY, ALL_PROXY, NO_PROXY",
    ):
        assert token in text, f"install.ps1 missing {token!r}"
