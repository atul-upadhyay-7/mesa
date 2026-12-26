"""Tests for the IPython-backed CommandConsole engine."""

import gc
import struct
import subprocess
import sys
import warnings
import weakref

import pytest
from matplotlib import pyplot as plt

import mesa
from mesa.visualization.command_console import ConsoleManager


def test_console_multiline_block_with_blank_line():
    """Multi-line blocks containing internal blank lines execute cleanly."""
    console = ConsoleManager(model=mesa.Model(rng=42))
    block = "if True:\n    a = 10\n\n    b = a + 5"
    console.execute_code(block, lambda _: None)
    console.execute_code("", lambda _: None)

    entries = console.get_entries()
    assert len(entries) == 1
    assert not entries[0].is_continuation
    assert not entries[0].is_error
    assert console.locals_dict["b"] == 15


def test_console_warnings_are_not_errors():
    """Warnings emitted on stderr must not mark the console entry as an error."""
    console = ConsoleManager()
    with warnings.catch_warnings():
        warnings.simplefilter("default")
        with pytest.warns(UserWarning, match="non-fatal warning"):
            console.execute_code(
                "import warnings; warnings.warn('non-fatal warning', UserWarning)",
                lambda _: None,
            )

    entry = console.get_entries()[-1]
    assert not entry.is_error


def test_console_ipython_introspection_and_magic(monkeypatch):
    """IPython object introspection (?) and line magics (%) work without hanging."""
    monkeypatch.setenv("TERM", "xterm-256color")
    console = ConsoleManager(model=mesa.Model(rng=42))
    console.execute_code("model?", lambda _: None)
    doc_entry = console.get_entries()[-1]
    assert "Model" in doc_entry.output
    assert not doc_entry.is_error

    console.execute_code("%timeit -n 1 -r 1 1 + 1", lambda _: None)
    magic_entry = console.get_entries()[-1]
    assert not magic_entry.is_error

    console.execute_code("5", lambda _: None)
    expr_entry = console.get_entries()[-1]
    assert not expr_entry.is_error
    assert expr_entry.output == "5\n"

    console.execute_code("'''a\nb'''", lambda _: None)
    multiline_entry = console.get_entries()[-1]
    assert not multiline_entry.is_error
    assert not multiline_entry.output.startswith("\n")

    console.execute_code("print('before'); exit()", lambda _: None)
    exit_entry = console.get_entries()[-1]
    assert exit_entry.is_error
    assert (
        exit_entry.output
        == "before\nSystemExit: exit() and quit() are disabled in the browser console.\n"
    )


def test_console_stdin_does_not_hang_on_input():
    """Calling input() receives an immediate EOF instead of hanging."""
    console = ConsoleManager()
    console.execute_code("input('prompt: ')", lambda _: None)

    entry = console.get_entries()[-1]
    assert entry.is_error
    assert "EOFError" in entry.output


def test_console_session_isolation_nocolor_and_no_disk_history():
    """Each ConsoleManager has an isolated shell, NoColor tracebacks, and disabled history."""
    c1 = ConsoleManager()
    c2 = ConsoleManager()

    assert c1.console is not c2.console
    assert c1.console.history_manager.enabled is False

    c1.execute_code("secret = 99", lambda _: None)
    c2.execute_code("secret", lambda _: None)

    err_entry = c2.get_entries()[-1]
    assert err_entry.is_error
    assert "NameError" in err_entry.output
    assert "\x1b[" not in err_entry.output


def test_console_preserves_stdout_stderr_chronological_order():
    """Interleaved stdout and stderr output appears in chronological order."""
    console = ConsoleManager()
    console.execute_code(
        "import sys; print('1 out'); print('2 err', file=sys.stderr); print('3 out')",
        lambda _: None,
    )

    entry = console.get_entries()[-1]
    assert not entry.is_error
    assert entry.output == "1 out\n2 err\n3 out\n"


def test_console_shells_and_model_freed_on_cls_and_gc():
    """IPython shells and bound models are reclaimed across cls resets and GC."""
    shell_refs = []
    model_refs = []

    for _ in range(5):
        model = mesa.Model(rng=42)
        cm = ConsoleManager(model=model)
        shell_refs.append(weakref.ref(cm.console))
        model_refs.append(weakref.ref(model))
        cm.execute_code("cls", lambda _: None)
        shell_refs.append(weakref.ref(cm.console))
        del model, cm

    gc.collect()

    assert sum(ref() is not None for ref in shell_refs) == 0
    assert sum(ref() is not None for ref in model_refs) == 0


def test_console_cls_preserves_model_and_variables():
    """Clearing the console with cls preserves model and user-defined variables."""
    model = mesa.Model(rng=42)
    console = ConsoleManager(model=model)
    console.execute_code("x = 123", lambda _: None)
    console.execute_code("cls", lambda _: None)
    console.execute_code("print(model is not None, x)", lambda _: None)

    entry = console.get_entries()[-1]
    assert not entry.is_error
    assert entry.output == "True 123\n"


def test_console_does_not_replace_main_module():
    """Creating a ConsoleManager must leave sys.modules['__main__'] unchanged."""
    main_before = sys.modules["__main__"]
    console = ConsoleManager()
    assert sys.modules["__main__"] is main_before
    del console


def test_console_clean_process_exit():
    """A script that creates a ConsoleManager and exits prints no stderr traceback."""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from mesa.visualization.command_console import ConsoleManager; cm = ConsoleManager()",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stderr == ""


def test_console_keeps_a_figure_as_png_on_its_entry():
    """A figure a command makes is captured as PNG bytes on that entry."""
    console = ConsoleManager(model=mesa.Model(rng=42))
    console.execute_code("import matplotlib.pyplot as plt", lambda _: None)
    console.execute_code("plt.plot([1, 2, 3])", lambda _: None)

    entry = console.get_entries()[-1]
    assert len(entry.figures) == 1
    png = entry.figures[0]
    assert png.startswith(b"\x89PNG\r\n\x1a\n")
    width, height = struct.unpack(">II", png[16:24])
    assert width > 0 and height > 0
    assert entry.model_time == 0.0
    assert entry.model_time_label == "model time 0.0"


def test_console_closes_the_figures_it_captures():
    """Captured figures are closed, so a long session does not pile them up."""
    console = ConsoleManager()
    console.execute_code("import matplotlib.pyplot as plt", lambda _: None)
    for _ in range(3):
        console.execute_code("plt.figure()", lambda _: None)

    assert plt.get_fignums() == []
    assert [len(entry.figures) for entry in console.get_entries()[-3:]] == [1, 1, 1]


def test_console_captures_a_figure_from_a_multi_line_block():
    """A figure made by a buffered block lands on the collapsed entry."""
    console = ConsoleManager()
    console.execute_code("import matplotlib.pyplot as plt", lambda _: None)
    console.execute_code("for size in (2, 3):", lambda _: None)
    console.execute_code("    plt.figure()", lambda _: None)
    console.execute_code("", lambda _: None)

    entries = console.get_entries()
    assert len(entries) == 2
    assert len(entries[-1].figures) == 2
    assert plt.get_fignums() == []


def test_console_without_matplotlib_still_runs(monkeypatch):
    """Without matplotlib the console runs code and captures no figure."""
    console = ConsoleManager()
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    monkeypatch.setitem(sys.modules, "matplotlib.pyplot", None)

    console.execute_code("value = 1 + 1", lambda _: None)

    entry = console.get_entries()[-1]
    assert console.locals_dict["value"] == 2
    assert entry.figures == []
    assert entry.model_time is None


def test_console_labels_a_command_that_moves_the_model_as_a_range():
    """A command that advances the model shows both times, not one state."""
    console = ConsoleManager(model=mesa.Model(rng=1))
    console.execute_code("import matplotlib.pyplot as plt", lambda _: None)
    console.execute_code("plt.figure(); model.run_for(5)", lambda _: None)

    entry = console.get_entries()[-1]
    assert len(entry.figures) == 1
    assert (entry.model_time, entry.model_time_after) == (0.0, 5.0)
    assert entry.model_time_label == "model time 0.0 to 5.0"


def test_console_labels_a_command_that_leaves_the_model_alone_with_one_time():
    """A command that does not move the model shows the single time."""
    console = ConsoleManager(model=mesa.Model(rng=1))
    console.execute_code("plt.figure()", lambda _: None)

    entry = console.get_entries()[-1]
    assert entry.model_time_label == "model time 0.0"
