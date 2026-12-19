from pathlib import Path


def test_simulation_uses_open3d_window_tick_callback():
    source = (Path(__file__).resolve().parents[1] / "experiments" /
              "run_interactive_simulation.py").read_text(encoding="utf-8")
    assert "window.set_on_tick_event(tick)" in source
    assert "app.add_timer_callback" not in source


def test_window_key_callback_returns_boolean_contract():
    source = (Path(__file__).resolve().parents[1] / "experiments" /
              "run_interactive_simulation.py").read_text(encoding="utf-8")
    assert "return gui.Widget.EventCallbackResult.IGNORED" not in source
    assert "return gui.Widget.EventCallbackResult.HANDLED" not in source
