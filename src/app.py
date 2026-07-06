"""Drama Subtitles — drag-and-drop desktop app."""
import queue
import threading
from pathlib import Path

from tkinterdnd2 import DND_FILES, TkinterDnD
import tkinter as tk
from tkinter import ttk

from src.subtitler import Subtitler
from src import lang


def parse_drop(data: str):
    """tkinterdnd2 encodes paths space-separated, braces around paths with spaces."""
    paths = []
    token = ""
    in_brace = False
    for ch in data:
        if ch == "{":
            in_brace = True
        elif ch == "}":
            in_brace = False
            paths.append(token)
            token = ""
        elif ch == " " and not in_brace:
            if token:
                paths.append(token)
                token = ""
        else:
            token += ch
    if token:
        paths.append(token)
    return [p for p in paths if p]


class App:
    def __init__(self, root):
        self.root = root
        root.title("Drama Subtitles")
        root.geometry("560x420")

        self.msg_queue = queue.Queue()
        self.job_queue = queue.Queue()
        self.subtitler = None
        self.worker_started = False

        top = ttk.Frame(root, padding=10)
        top.pack(fill="x")
        ttk.Label(top, text="Subtitle languages:").pack(side="left")
        self.lang_vars = {}
        for code in lang.TARGETS:
            var = tk.BooleanVar(value=True)
            self.lang_vars[code] = var
            ttk.Checkbutton(
                top, text=lang.display_name(code), variable=var
            ).pack(side="left", padx=6)

        self.drop = tk.Label(
            root,
            text="\n\nDrag video files here\n\n",
            relief="ridge",
            borderwidth=2,
        )
        self.drop.pack(fill="x", padx=10, pady=10)
        self.drop.drop_target_register(DND_FILES)
        self.drop.dnd_bind("<<Drop>>", self.on_drop)

        self.status = tk.Text(root, height=14, state="disabled")
        self.status.pack(fill="both", expand=True, padx=10, pady=(0, 10))

        self.root.after(100, self.poll_messages)

    def log(self, text):
        self.status.configure(state="normal")
        self.status.insert("end", text + "\n")
        self.status.see("end")
        self.status.configure(state="disabled")
        self._last_was_progress = False

    def set_progress(self, text):
        """Update an in-place progress line instead of appending a new one."""
        self.status.configure(state="normal")
        if getattr(self, "_last_was_progress", False):
            # Remove the previous progress line (the last real line before the
            # trailing empty line) so progress updates in place, not spammed.
            self.status.delete("end-2l linestart", "end-1l linestart")
        self.status.insert("end", text + "\n")
        self.status.see("end")
        self.status.configure(state="disabled")
        self._last_was_progress = True

    def selected_targets(self):
        return [c for c in lang.TARGETS if self.lang_vars[c].get()]

    def on_drop(self, event):
        targets = self.selected_targets()
        if not targets:
            self.log("Please select at least one subtitle language.")
            return
        files = parse_drop(event.data)
        for f in files:
            self.job_queue.put((f, targets))
            self.log(f"Queued: {Path(f).name}")
        self.ensure_worker()

    def ensure_worker(self):
        if not self.worker_started:
            self.worker_started = True
            threading.Thread(target=self.worker, daemon=True).start()

    def worker(self):
        self.msg_queue.put(("log", "Loading models (first run downloads them)..."))
        self.subtitler = Subtitler()
        while True:
            video, targets = self.job_queue.get()
            name = Path(video).name
            self.msg_queue.put(("log", f"Processing: {name}"))

            last_pct = {}

            def progress(stage, frac, name=name):
                pct = int(frac * 100)
                if last_pct.get(stage) == pct:
                    return  # only emit when the whole-percent value changes
                last_pct[stage] = pct
                self.msg_queue.put(("progress", f"  {name}: {stage} {pct}%"))

            try:
                res = self.subtitler.process(video, targets, progress=progress)
                if res["written"]:
                    langs = ", ".join(res["written"].keys())
                    self.msg_queue.put(("log", f"OK  {name}: wrote {langs}"))
                for lg, err in res["errors"].items():
                    self.msg_queue.put(("log", f"ERR {name} [{lg}]: {err}"))
            except Exception as e:
                self.msg_queue.put(("log", f"ERR {name}: {e}"))

    def poll_messages(self):
        try:
            while True:
                kind, payload = self.msg_queue.get_nowait()
                if kind == "log":
                    self.log(payload)
                elif kind == "progress":
                    self.set_progress(payload)
        except queue.Empty:
            pass
        self.root.after(100, self.poll_messages)


def main():
    root = TkinterDnD.Tk()
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
