"""The state folder when a packaged (MSIX) Windows app starts the server.

Such an app, some desktop MCP clients among them, has Windows redirect every
write its processes make under AppData into a private folder of its own, which
a Houdini started from the Start menu never sees. These tests play Windows on
any system: the store module is handed a `sys` that says win32 and an AppData
laid out in a temporary folder, so no real redirection is needed.
"""

from __future__ import annotations

import builtins
import types
from pathlib import Path

import pytest

from nscr_houdini_mcp import store as store_module

APP = "Claude_pzs8sxrjxfjjc"


@pytest.fixture
def windows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """A profile with AppData in it, as Windows lays one out, for the store module."""
    profile = tmp_path / "profile"
    local = profile / "AppData" / "Local"
    roaming = profile / "AppData" / "Roaming"
    for folder in (local / "Packages", roaming):
        folder.mkdir(parents=True)
    monkeypatch.setattr(store_module, "sys", types.SimpleNamespace(platform="win32"))
    monkeypatch.setenv("USERPROFILE", str(profile))
    monkeypatch.setenv("HOME", str(profile))
    monkeypatch.setenv("LOCALAPPDATA", str(local))
    monkeypatch.setenv("APPDATA", str(roaming))
    monkeypatch.delenv(store_module.HOME_ENV_VAR, raising=False)
    monkeypatch.setattr(store_module, "_redirect_known", False)
    monkeypatch.setattr(store_module, "_redirect", None)
    return {"profile": profile, "local": local, "roaming": roaming}


def redirected(monkeypatch: pytest.MonkeyPatch, app: str | None) -> None:
    monkeypatch.setattr(store_module, "redirecting_app", lambda: app)


def private_folder(local: Path, app: str = APP) -> Path:
    """Where a packaged app's writes under `%LOCALAPPDATA%` really go."""
    return local / "Packages" / app / "LocalCache" / "Local"


# Section: where the state folder is


def test_a_redirected_process_keeps_its_state_in_the_profile(
    windows: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    redirected(monkeypatch, APP)
    assert store_module.default_home() == windows["profile"] / store_module.PROFILE_DIR_NAME


def test_a_plain_process_keeps_the_usual_folder_under_local_app_data(
    windows: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    redirected(monkeypatch, None)
    assert store_module.default_home() == windows["local"] / store_module.APP_DIR_NAME


def test_a_plain_process_follows_a_redirected_one_to_the_profile(
    windows: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    # A server started by the desktop app made the folder; a terminal, or a
    # Houdini without the package's variable, has to land in the same one.
    redirected(monkeypatch, None)
    (windows["profile"] / store_module.PROFILE_DIR_NAME).mkdir()
    assert store_module.default_home() == windows["profile"] / store_module.PROFILE_DIR_NAME


def test_the_override_wins_inside_a_packaged_app_too(
    windows: dict[str, Path], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    redirected(monkeypatch, APP)
    monkeypatch.setenv(store_module.HOME_ENV_VAR, str(tmp_path / "chosen"))
    assert store_module.default_home() == tmp_path / "chosen"


# Section: finding out whether writes are redirected


def test_a_probe_that_lands_where_it_was_aimed_finds_no_app(
    windows: dict[str, Path],
) -> None:
    (windows["local"] / "Packages" / APP / "LocalCache" / "Local").mkdir(parents=True)
    assert store_module._probe_redirect() is None
    leftovers = [
        path.name
        for path in windows["local"].iterdir()
        if path.name.startswith(store_module.PROBE_PREFIX)
    ]
    assert leftovers == []


def test_a_probe_that_lands_in_an_app_private_folder_names_the_app(
    windows: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    local = windows["local"]
    (local / "Packages" / "Other_app").mkdir()
    private = private_folder(local)
    private.mkdir(parents=True)

    def redirecting_open(file, *args, **kwargs):
        # What Windows does for a process inside the package.
        path = Path(file)
        if path.parent == local:
            path = private / path.name
        return builtins.open(path, *args, **kwargs)

    monkeypatch.setattr(store_module, "open", redirecting_open, raising=False)
    assert store_module._probe_redirect() == APP


def test_a_probe_with_no_packages_folder_finds_no_app(
    windows: dict[str, Path],
) -> None:
    (windows["local"] / "Packages").rmdir()
    assert store_module._probe_redirect() is None


def test_the_probe_runs_once_per_process(
    windows: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = []
    monkeypatch.setattr(store_module, "_probe_redirect", lambda: calls.append(1) or APP)
    assert store_module.redirecting_app() == APP
    assert store_module.redirecting_app() == APP
    assert calls == [1]


def test_nothing_is_redirected_off_windows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(store_module, "sys", types.SimpleNamespace(platform="linux"))
    monkeypatch.setattr(store_module, "_probe_redirect", lambda: APP)
    assert store_module.redirecting_app() is None
    assert store_module.virtualized_location("/home/someone/.local/state/x") is None
    assert store_module.sandboxed_copy("/home/someone/.local/state/x") is None


# Section: paths a Houdini from the Start menu would not see


def test_a_path_in_an_app_private_folder_is_named_for_its_app(
    windows: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Seen from outside the app, which is where status usually runs.
    redirected(monkeypatch, None)
    path = private_folder(windows["local"]) / store_module.APP_DIR_NAME / "houdini-python"
    warning = store_module.virtualized_location(path)
    assert warning is not None
    assert APP in warning
    assert "Start menu" in warning


def test_app_data_is_flagged_only_inside_a_packaged_app(
    windows: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    for root in (windows["local"], windows["roaming"]):
        path = root / store_module.APP_DIR_NAME
        redirected(monkeypatch, None)
        assert store_module.virtualized_location(path) is None
        redirected(monkeypatch, APP)
        warning = store_module.virtualized_location(path)
        assert warning is not None
        assert APP in warning
        assert store_module.HOME_ENV_VAR in warning


def test_app_data_is_compared_the_way_windows_compares_names(
    windows: dict[str, Path],
) -> None:
    path = str(windows["local"] / store_module.APP_DIR_NAME).upper().replace("\\", "/")
    assert store_module.virtualized_location(path, family=APP) is not None


def test_the_profile_folder_is_never_flagged(
    windows: dict[str, Path],
) -> None:
    path = windows["profile"] / store_module.PROFILE_DIR_NAME
    assert store_module.virtualized_location(path, family=APP) is None


def test_a_path_missing_outside_is_found_in_the_app_private_folder(
    windows: dict[str, Path],
) -> None:
    aimed = windows["local"] / store_module.APP_DIR_NAME / "houdini-python" / "package-1"
    assert store_module.sandboxed_copy(aimed) is None
    hidden = private_folder(windows["local"]) / store_module.APP_DIR_NAME / "houdini-python"
    (hidden / "package-1").mkdir(parents=True)
    assert store_module.sandboxed_copy(aimed) == hidden / "package-1"


def test_a_path_outside_app_data_has_no_private_copy(
    windows: dict[str, Path],
) -> None:
    hidden = private_folder(windows["local"]) / "elsewhere"
    hidden.mkdir(parents=True)
    assert store_module.sandboxed_copy(windows["profile"] / "elsewhere") is None
