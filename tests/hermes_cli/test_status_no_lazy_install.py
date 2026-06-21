"""Regression: status / config-resolution paths must be side-effect-free.

The dashboard SPA polls ``/api/status`` every few seconds, and the endpoint is
in ``PUBLIC_API_PATHS`` (an unauthenticated liveness probe). It previously
resolved gateway config on every call, which ran each plugin adapter's
``check_fn`` — and adapter ``check_fn``s lazy-install their SDK via
``tools.lazy_deps.ensure`` on first call. In a sealed venv (NixOS / uv venv
with no ``pip``) that install can never persist, so it re-ran the
pip → ensurepip → ``pip install`` ladder on every poll, stalling the UI for
seconds per request.

The same install ladder is reachable from a *periodic* in-process caller, not
just the request-driven ``/api/status`` handler: every code path that resolves
gateway config funnels through ``gateway.config._apply_env_overrides()`` (cron
delivery-target resolution, job delivery, any background status recompute), and
that pass is what runs the adapter ``check_fn``s. So a background loop that
recomputes gateway config while the dashboard is idle would re-fire the ladder
just like a poll did. The single guard in ``_apply_env_overrides`` therefore
covers BOTH callers — the request path and any periodic path — because they
share that one chokepoint.

These tests assert that:
  * ``GET /api/status`` never shells out to a package installer;
  * the shared ``load_gateway_config`` chokepoint stays install-free even with
    an enabled platform (which forces ``check_fn`` into its install branch) and
    even when called *repeatedly*, as a periodic background loop would;
  * the guard is load-bearing — neuter it and the same path DOES install.
"""

from __future__ import annotations

import contextlib
import subprocess
import textwrap
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hermes_cli import web_server


def _argv_text(cmd) -> str:
    if isinstance(cmd, (list, tuple)):
        return " ".join(str(part) for part in cmd)
    return str(cmd)


def _looks_like_install(cmd) -> bool:
    text = _argv_text(cmd)
    if "ensurepip" in text:
        return True
    return "pip" in text and ("install" in text or "--version" in text)


@pytest.fixture
def install_tripwire(monkeypatch):
    """Make any pip/ensurepip subprocess a hard test failure."""
    calls: list[str] = []
    real_run = subprocess.run
    real_popen = subprocess.Popen

    def guarded_run(*args, **kwargs):
        cmd = args[0] if args else kwargs.get("args")
        if _looks_like_install(cmd):
            calls.append(_argv_text(cmd))
            raise AssertionError(f"unexpected installer subprocess: {_argv_text(cmd)}")
        return real_run(*args, **kwargs)

    def guarded_popen(*args, **kwargs):
        cmd = args[0] if args else kwargs.get("args")
        if _looks_like_install(cmd):
            calls.append(_argv_text(cmd))
            raise AssertionError(f"unexpected installer subprocess: {_argv_text(cmd)}")
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", guarded_run)
    monkeypatch.setattr(subprocess, "Popen", guarded_popen)
    return calls


@pytest.fixture
def loopback_client(monkeypatch):
    prev_host = getattr(web_server.app.state, "bound_host", None)
    prev_port = getattr(web_server.app.state, "bound_port", None)
    prev_required = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.bound_host = "127.0.0.1"
    web_server.app.state.bound_port = 8080
    web_server.app.state.auth_required = False
    client = TestClient(web_server.app, base_url="http://127.0.0.1:8080")
    try:
        yield client
    finally:
        web_server.app.state.bound_host = prev_host
        web_server.app.state.bound_port = prev_port
        web_server.app.state.auth_required = prev_required


def test_status_does_not_trigger_lazy_install(loopback_client, install_tripwire):
    """A status poll must not shell out to pip/ensurepip/uv install."""
    resp = loopback_client.get("/api/status")
    assert resp.status_code == 200
    assert install_tripwire == [], (
        "/api/status triggered an installer subprocess: " + ", ".join(install_tripwire)
    )


def test_load_gateway_config_does_not_trigger_lazy_install(install_tripwire):
    """The config-resolution path status depends on stays install-free."""
    from gateway.config import load_gateway_config

    load_gateway_config()
    assert install_tripwire == [], (
        "load_gateway_config triggered an installer subprocess: "
        + ", ".join(install_tripwire)
    )


def test_installs_suppressed_makes_ensure_refuse_instead_of_installing(
    install_tripwire,
):
    """``installs_suppressed()`` converts a missing feature to a read-only refusal.

    Inside the scope, ``ensure`` for an unsatisfiable feature raises
    ``FeatureUnavailable`` (which adapter ``check_fn``s already treat as "not
    available") rather than shelling out to an installer.
    """
    from tools import lazy_deps

    # Pick any real feature whose deps are not satisfied in the test venv so we
    # exercise the install branch; if everything happens to be installed there
    # is nothing to assert about suppression, so skip.
    feature = next(
        (f for f in lazy_deps.LAZY_DEPS if lazy_deps.feature_missing(f)),
        None,
    )
    if feature is None:
        pytest.skip("no lazy feature is missing in this venv")

    with lazy_deps.installs_suppressed():
        with pytest.raises(lazy_deps.FeatureUnavailable):
            lazy_deps.ensure(feature, prompt=False)

    assert install_tripwire == [], "suppressed ensure() still shelled out to installer"


# ---------------------------------------------------------------------------
# Periodic / background status path.
#
# The bug report this guards against: while the dashboard is fully idle (zero
# HTTP requests), an in-process loop that recomputes gateway status still fired
# the pip/ensurepip/uv-install ladder roughly every few seconds. Every such
# recompute resolves gateway config, and config resolution runs each enabled
# platform's ``check_fn``, which lazy-installs the SDK. The fixtures below force
# that install branch (an enabled platform with an unsatisfied SDK) in an
# isolated HERMES_HOME, then drive ``load_gateway_config`` REPEATEDLY — the
# shape of a periodic loop — and assert it stays install-free.
# ---------------------------------------------------------------------------


def _missing_platform_feature():
    """A ``platform.<name>`` lazy feature whose SDK is not installed here.

    Returns ``(feature, platform_name)`` or ``None`` when every platform SDK is
    already present (then the install branch can't be exercised and the caller
    skips).
    """
    from tools import lazy_deps

    for feature in lazy_deps.LAZY_DEPS:
        if not feature.startswith("platform."):
            continue
        if lazy_deps.feature_missing(feature):
            return feature, feature.split(".", 1)[1]
    return None


@pytest.fixture
def home_with_enabled_platform(tmp_path, monkeypatch):
    """Isolated HERMES_HOME whose config enables a platform with a missing SDK.

    Enabling the platform is what pushes ``check_fn`` into its install branch
    during config resolution — otherwise a not-configured platform short-circuits
    before ``ensure`` and the test would pass vacuously.
    """
    found = _missing_platform_feature()
    if found is None:
        pytest.skip("no platform SDK is missing in this venv")
    _feature, platform = found

    home = tmp_path / "hermes_home"
    home.mkdir()
    # Minimal config: enable the platform and give it just enough config that the
    # adapter's check_fn proceeds to the SDK-import (ensure) step.
    (home / "config.yaml").write_text(
        textwrap.dedent(
            f"""\
            gateway:
              platforms:
                {platform}:
                  enabled: true
            {platform}:
              enabled: true
            """
        )
    )
    monkeypatch.setenv("HERMES_HOME", str(home))
    return platform


def test_periodic_gateway_config_resolution_is_install_free(
    home_with_enabled_platform, install_tripwire
):
    """A periodic loop recomputing gateway status must not install — ever.

    Calls ``load_gateway_config`` repeatedly (the shape of an idle background
    poller) with an enabled platform forcing the ``check_fn`` install branch.
    The shared ``_apply_env_overrides`` guard must keep every iteration
    install-free.
    """
    from gateway.config import load_gateway_config

    for _ in range(3):
        load_gateway_config()

    assert install_tripwire == [], (
        "periodic load_gateway_config() shelled out to an installer: "
        + ", ".join(install_tripwire)
    )


def test_guard_is_load_bearing_neutered_path_would_install(
    home_with_enabled_platform, monkeypatch
):
    """Negated-fix sanity check: the guard is not protecting a dead path.

    Neuter ``installs_suppressed`` to a no-op so ``_apply_env_overrides`` no
    longer suppresses installs, then assert what config resolution does when
    left unguarded. On a tree where adapter ``check_fn``s still lazy-install
    (<= v0.19.x) it must reach the installer subprocess — proving the passing
    tests above are a genuine guard rather than a vacuous pass. On a tree that
    carries upstream's ``check_fn`` / ``ensure_deps_fn`` split (v0.20.x+) the
    installer is confined to ``create_adapter`` and config resolution must
    stay install-free even unguarded — the assertion flips accordingly (see
    below), so this test keeps meaning something on both sides of that change.

    The suite-wide autouse fixture in ``tests/conftest.py`` sets
    ``HERMES_DISABLE_LAZY_INSTALLS=1`` so no unit test ever shells out to pip.
    That kill switch short-circuits ``ensure()`` *before* the installer, which
    would make this negation vacuous — it would observe no install for the
    wrong reason. Opt back out for this test only (the same thing
    ``tests/tools/test_lazy_deps.py`` does), so the only thing standing between
    config resolution and pip is the guard under test. No install is actually
    executed: ``record_run``/``record_popen`` below raise before delegating.
    """
    monkeypatch.delenv("HERMES_DISABLE_LAZY_INSTALLS", raising=False)

    import tools.lazy_deps as lazy_deps

    @contextlib.contextmanager
    def _noop():
        yield

    # _apply_env_overrides does ``from tools.lazy_deps import installs_suppressed``
    # at call time, so patching the module attribute is sufficient.
    monkeypatch.setattr(lazy_deps, "installs_suppressed", _noop)

    installs: list[str] = []
    real_run = subprocess.run
    real_popen = subprocess.Popen

    def record_run(*args, **kwargs):
        cmd = args[0] if args else kwargs.get("args")
        if _looks_like_install(cmd):
            installs.append(_argv_text(cmd))
            raise FileNotFoundError("installer blocked in test")  # don't actually run
        return real_run(*args, **kwargs)

    def record_popen(*args, **kwargs):
        cmd = args[0] if args else kwargs.get("args")
        if _looks_like_install(cmd):
            installs.append(_argv_text(cmd))
            raise FileNotFoundError("installer blocked in test")
        return real_popen(*args, **kwargs)

    monkeypatch.setattr(subprocess, "run", record_run)
    monkeypatch.setattr(subprocess, "Popen", record_popen)

    from gateway.config import load_gateway_config

    # Upstream split the probe from the installer (v0.20.x): a registry entry
    # now carries a passive ``check_fn`` ("is the SDK importable?") plus a
    # separate ``ensure_deps_fn`` that actually installs, and the installer is
    # only reachable from ``create_adapter`` — i.e. when the platform is
    # enabled, configured, and about to connect. On such a tree config
    # resolution CANNOT install, so the negation below would fail for a good
    # reason: the bug this guard exists for is fixed upstream. Assert the new
    # invariant instead of the old one, and keep the guard as belt-and-braces.
    from gateway.platform_registry import platform_registry

    load_gateway_config()

    # Look the entry up AFTER the call: config resolution is what runs plugin
    # discovery, so the registry is empty before it.
    entry = platform_registry.get(home_with_enabled_platform)
    upstream_split_landed = entry is not None and getattr(entry, "ensure_deps_fn", None) is not None

    if upstream_split_landed:
        assert installs == [], (
            "config resolution installed despite the upstream check_fn / "
            "ensure_deps_fn split — the installer escaped create_adapter: "
            + ", ".join(installs)
        )
    else:
        assert installs, (
            "neutering installs_suppressed() did NOT cause an install — the "
            "passing test may be vacuous (this path never installs even "
            "unguarded)"
        )
