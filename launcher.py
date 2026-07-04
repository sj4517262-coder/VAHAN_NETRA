"""
Indian ALPR - GUI Launcher
Run: python launcher.py
A simple control panel to launch all parts of the system.
"""
import os
import sys
import subprocess
import threading
import webbrowser
import tkinter as tk
from tkinter import filedialog, messagebox

import config

# Use the SAME python that's running this launcher (works inside venv)
PYTHON = sys.executable
BASE = os.path.dirname(os.path.abspath(__file__))


def run_script(args, wait_msg=None):
    """Run a python script in a background thread so GUI stays responsive."""
    def task():
        try:
            subprocess.run([PYTHON] + args, cwd=BASE)
        except Exception as e:
            messagebox.showerror("Error", str(e))
    threading.Thread(target=task, daemon=True).start()


class LauncherApp:
    def __init__(self, root):
        self.root = root
        root.title("Indian ALPR - Control Panel")
        root.geometry("440x560")
        root.configure(bg="#0f172a")
        root.resizable(False, False)

        # ---------- Header ----------
        tk.Label(root, text="🚗 Indian ALPR System",
                 font=("Segoe UI", 20, "bold"),
                 bg="#0f172a", fg="#38bdf8").pack(pady=(24, 2))
        tk.Label(root, text="Automatic License Plate Recognition",
                 font=("Segoe UI", 10),
                 bg="#0f172a", fg="#94a3b8").pack(pady=(0, 20))

        # ---------- Buttons ----------
        self._btn("🎥  Start Webcam Detection", "#22c55e", self.start_webcam)
        self._btn("🎬  Process a Video File", "#3b82f6", self.start_video)
        self._btn("🌐  Open Dashboard", "#a855f7", self.open_dashboard)
        self._btn("📏  Calibrate Speed", "#f59e0b", self.start_calibrate)
        self._btn("📂  Open Captures Folder", "#0ea5e9", self.open_captures)
        self._btn("❌  Exit", "#ef4444", root.quit)

        # ---------- Status ----------
        self.status = tk.Label(root, text="Ready.", font=("Segoe UI", 9),
                               bg="#1e293b", fg="#e2e8f0", anchor="w",
                               padx=10, pady=8)
        self.status.pack(side="bottom", fill="x")

    def _btn(self, text, color, command):
        b = tk.Button(self.root, text=text, command=command,
                      font=("Segoe UI", 12, "bold"),
                      bg=color, fg="white", activebackground=color,
                      relief="flat", cursor="hand2",
                      width=30, height=2, bd=0)
        b.pack(pady=7)
        return b

    def set_status(self, msg):
        self.status.config(text=msg)

    # ---------- Actions ----------
    def start_webcam(self):
        self.set_status("Starting webcam... (a camera window will open)")
        run_script(["alpr_webcam.py"])

    def start_video(self):
        path = filedialog.askopenfilename(
            title="Select a video file",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv"),
                       ("All files", "*.*")])
        if not path:
            self.set_status("Video selection cancelled.")
            return
        self.set_status(f"Processing video: {os.path.basename(path)}")
        run_script(["alpr_video.py", path])

    def open_dashboard(self):
        self.set_status("Starting dashboard server...")
        run_script(["dashboard.py"])
        # give the server a moment, then open browser
        self.root.after(2500,
                        lambda: webbrowser.open("http://127.0.0.1:5000"))

    def start_calibrate(self):
        calib = os.path.join(BASE, "calibrate.py")
        if not os.path.exists(calib):
            messagebox.showwarning(
                "Not found",
                "calibrate.py not found. Skipping.")
            return
        self.set_status("Starting calibration...")
        run_script(["calibrate.py"])

    def open_captures(self):
        folder = config.CAPTURE_DIR
        os.makedirs(folder, exist_ok=True)
        self.set_status("Opened captures folder.")
        if sys.platform.startswith("win"):
            os.startfile(folder)
        elif sys.platform == "darwin":
            subprocess.run(["open", folder])
        else:
            subprocess.run(["xdg-open", folder])


def main():
    root = tk.Tk()
    LauncherApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()