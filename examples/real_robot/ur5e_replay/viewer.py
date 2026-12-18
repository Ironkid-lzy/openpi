"""Desktop inspector for recorded UR5e observations. No robot or network endpoints."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import time
import tkinter as tk
from tkinter import filedialog
from tkinter import messagebox
from tkinter import ttk
import traceback

import mujoco
import numpy as np
from PIL import Image
from PIL import ImageTk

from examples.real_robot.ur5e_replay import batch
from examples.real_robot.ur5e_replay import interactive
from examples.real_robot.ur5e_replay import recording

BASE = Path(__file__).resolve().parents[3]
HOME = Path.home()
BG, PANEL, FIELD = "#0c131d", "#14202f", "#223349"
TEXT, MUTED, MINT, AMBER = "#edf3fb", "#a2b5cc", "#62e1c1", "#ffba70"
FONT = "Noto Sans CJK SC"
HELD_OUT = ("episode_000", "episode_010", "episode_021", "episode_031", "episode_042")
ALERTS = {
    "position_jump": "位置跳变",
    "rotation_jump": "旋转跳变",
    "gripper_chatter": "夹爪反复开合",
    "workspace_out_of_bounds": "超出工作空间",
    "gripper_out_of_bounds": "夹爪越界",
    "controller_saturation": "控制器饱和",
    "large_tracking_error": "位置跟踪误差",
    "large_rotation_tracking_error": "旋转跟踪误差",
    "robot_table_contact": "桌面或地面接触",
}


def label(parent, text="", color=TEXT, size=11, **kw):
    return tk.Label(parent, text=text, fg=color, bg=parent["bg"], font=(FONT, size), anchor="w", **kw)


def button(parent, text, command, *, primary=False):
    return tk.Button(
        parent,
        text=text,
        command=command,
        relief="flat",
        bd=0,
        padx=10,
        pady=6,
        bg=MINT if primary else FIELD,
        fg=BG if primary else TEXT,
        font=(FONT, 10, "bold"),
        cursor="hand2",
        activebackground="#91eddb",
        activeforeground=BG,
    )


def combo(parent, values, width=16):
    box = ttk.Combobox(parent, values=values, width=width, state="readonly", font=(FONT, 10))
    if values:
        box.current(0)
    return box


def picture(widget, array, size):
    image = Image.fromarray(array).resize(size, Image.Resampling.BILINEAR)
    widget.photo = ImageTk.PhotoImage(image)
    widget.configure(image=widget.photo)


def worker_command(args, kind, checkpoint, weights, stride, episodes, output):
    checkout = BASE if kind == "teacher" else args.research
    if kind != "teacher" and not (checkout / "src/openpi/policies/ur5e_vap_policy.py").exists():
        raise FileNotFoundError(f"找不到 Student 策略代码: {checkout}")
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(str(checkout / name) for name in ("src", "packages/openpi-client/src"))
    env.setdefault("OPENPI_DATA_HOME", str(args.openpi / "data/openpi_cache"))
    env.setdefault("HF_LEROBOT_HOME", str(args.openpi / "data/lerobot"))
    env.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    cmd = [
        str(args.openpi / ".venv/bin/python"),
        "-u",
        "-m",
        "examples.real_robot.ur5e_replay.batch",
        "--kind",
        kind,
        "--checkpoint",
        str(checkpoint),
        "--weights",
        weights,
        "--execute-steps",
        str(stride),
        "--output",
        str(output),
        *map(str, episodes),
    ]
    return cmd, env


class Viewer:
    def __init__(self, root, args):
        self.root, self.args = root, args
        self.episodes = sorted(p for p in args.dataset.glob("episode_*") if (p / "steps.npz").is_file())
        if not self.episodes:
            raise FileNotFoundError(f"找不到示范: {args.dataset}")
        self.worker = None
        self.runs = []
        self.playing = False
        self.index = 0
        self.deadline = 0
        self.drag = (0, 0)
        self.output = args.output
        self.ready = False
        self.viewport = interactive.Viewport()
        root.title("UR5e  ·  动作检查台")
        root.configure(bg=BG)
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.report_callback_exception = self.on_error
        root.tk.call("tk", "scaling", 96 / 72)  # Physical DPI can be far off on remote displays.
        root.option_add("*TCombobox*Listbox.font", (FONT, 10))
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "TCombobox",
            padding=6,
            arrowsize=15,
            arrowcolor=TEXT,
            background=FIELD,
            bordercolor=FIELD,
            lightcolor=FIELD,
            darkcolor=FIELD,
        )
        for key, color in [
            ("fieldbackground", FIELD),
            ("foreground", TEXT),
            ("selectforeground", TEXT),
            ("selectbackground", FIELD),
        ]:
            style.map("TCombobox", **{key: [("disabled", color), ("readonly", color)]})
        header = tk.Frame(root, bg=BG)
        header.pack(fill="x", padx=18, pady=10)
        label(header, "UR5e   /   动作检查台", TEXT, 16).pack(side="left")
        label(header, "     MuJoCo   •   15 Hz   /   仅仿真", MINT, 10).pack(side="left")
        button(header, "打开预测目录", self.open_saved).pack(side="right")
        button(header, "查看输出", self.show_output).pack(side="right", padx=8)
        self.history = button(header, "最近推理  ▾", self.show_history)
        self.history.pack(side="right")
        self.menu = tk.Menu(root, tearoff=False, bg=FIELD, fg=TEXT, font=(FONT, 10))
        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", expand=True, padx=16)
        left = tk.Frame(body, bg=PANEL, padx=14, pady=12, width=280)
        left.pack(side="left", fill="y")
        left.pack_propagate(flag=False)
        right = tk.Frame(body, bg=PANEL, padx=12, pady=12, width=274)
        right.pack(side="right", fill="y")
        right.pack_propagate(flag=False)
        center = tk.Frame(body, bg=BG)
        center.pack(fill="both", expand=True, padx=12)
        self.settings(left)
        self.details(right)
        self.controls(center)
        self.status = label(root, "", MUTED, 10)
        self.status.pack(fill="x", padx=18, pady=9)
        root.minsize(1120, 720)
        root.geometry(f"{min(1440, root.winfo_screenwidth() - 60)}x{min(920, root.winfo_screenheight() - 100)}")
        root.update_idletasks()
        self.viewport.preview(self.episodes[0])
        self.draw()
        self.status.config(text="首帧预览    ·    选择模型和一条或多条示范  ·  点击「开始仿真」")
        root.after(40, self.tick)
        if args.run:
            self.open_runs(args.run, autoplay=False)

    def settings(self, parent):
        label(parent, "策略模型", MINT).pack(anchor="w")
        self.model = combo(parent, list(batch.MODELS.values()))
        self.model.pack(fill="x", pady=(6, 10))
        self.model.bind("<<ComboboxSelected>>", self.refresh)
        label(parent, "Checkpoint  /  训练步数", MUTED, 10).pack(anchor="w")
        self.ckpt = combo(parent, [])
        self.ckpt.pack(fill="x", pady=(4, 8))
        options = tk.Frame(parent, bg=PANEL)
        options.pack(fill="x", pady=(0, 12))
        self.weights = combo(options, ["online", "ema"], 7)
        self.weights.pack(side="left")
        self.stride = combo(options, list(range(10, 0, -1)), 3)
        self.stride.pack(side="right")
        label(options, "每块执行", MUTED, 10).pack(side="right", padx=5)
        self.refresh()
        self.selection = label(parent, "", MINT)
        self.selection.pack(anchor="w")
        buttons = tk.Frame(parent, bg=PANEL)
        buttons.pack(fill="x", pady=7)
        button(buttons, "留出集 5 条", lambda: self.select(self.held_out)).pack(side="left")
        button(buttons, "清空", lambda: self.select([])).pack(side="right")
        self.start = button(parent, "开始仿真", self.start_batch, primary=True)
        self.start.pack(side="bottom", fill="x", pady=(10, 0))
        scroll = ttk.Scrollbar(parent)
        self.listbox = tk.Listbox(
            parent,
            selectmode=tk.MULTIPLE,
            exportselection=False,
            fg=TEXT,
            bg=BG,
            selectbackground="#215c59",
            selectforeground=MINT,
            relief="flat",
            highlightthickness=0,
            font=(FONT, 11),
            activestyle="none",
            yscrollcommand=scroll.set,
        )
        scroll.config(command=self.listbox.yview)
        scroll.pack(side="right", fill="y")
        self.listbox.pack(fill="both", expand=True)
        self.held_out = [i for i, p in enumerate(self.episodes) if p.name in HELD_OUT]
        for i, path in enumerate(self.episodes):
            held = "      留出" if i in self.held_out else ""
            self.listbox.insert("end", "   " + path.name + held)
        self.listbox.bind("<<ListboxSelect>>", self.count)
        self.select(self.held_out[:2] or [0])

    def select(self, indices):
        self.listbox.selection_clear(0, "end")
        for i in indices:
            if i < len(self.episodes):
                self.listbox.selection_set(i)
        self.count()

    def count(self, event=None):
        self.selection.config(text=f"实录示范    {len(self.listbox.curselection())} / {len(self.episodes)}")

    def refresh(self, event=None):
        self.kind = list(batch.MODELS)[self.model.current()]
        self.paths = batch.checkpoints(self.args.models, self.kind)
        self.ckpt.set("")
        multiple = len({p.parent for p in self.paths}) > 1
        self.ckpt["values"] = [f"{p.name}  ·  {p.parent.name}" if multiple else p.name for p in self.paths]
        if self.paths:
            self.ckpt.current(0)
        if self.kind == "teacher":
            self.weights.current(0)
        self.weights.configure(state="disabled" if self.kind == "teacher" else "readonly")

    def details(self, parent):
        label(parent, "实录相机   /   RGB", MINT).pack(anchor="w")
        self.rgb = label(parent)
        self.rgb.pack(pady=8)
        label(parent, "TCP   ·   XYZ  (mm)", MUTED, 10).pack(anchor="w")
        self.tcp = label(parent, "等待模型预测", size=10, justify="left")
        self.tcp.pack(fill="x", pady=5)
        self.alert = label(parent, "", AMBER, 10, wraplength=242, justify="left")
        self.alert.pack(fill="x")
        self.events = combo(parent, ["动作告警", "夹爪越界", "全部告警"])
        self.events.pack(fill="x", pady=(9, 5))
        self.events.bind("<<ComboboxSelected>>", lambda e: self.update_events())
        self.alert_list = tk.Listbox(
            parent,
            bg=PANEL,
            fg=AMBER,
            selectbackground=FIELD,
            relief="flat",
            font=(FONT, 10),
            activestyle="none",
            highlightthickness=0,
            exportselection=False,
        )
        scroll = ttk.Scrollbar(parent, command=self.alert_list.yview)
        self.alert_list.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        self.alert_list.pack(fill="both", expand=True)
        self.alert_list.bind("<<ListboxSelect>>", self.goto_alert)
        self.alert_frames = []

    def controls(self, parent):
        self.title = label(parent, f"初始姿态    /    {self.episodes[0].name}", TEXT, 12)
        self.title.pack(fill="x", pady=(0, 6))
        bar = tk.Frame(parent, bg=BG)
        bar.pack(side="bottom", fill="x", pady=5)
        self.play = button(bar, "播放", self.toggle, primary=True)
        self.play.pack(side="left")
        for name, cb in [
            ("上一帧", lambda: self.seek(self.index - 1)),
            ("下一帧", lambda: self.seek(self.index + 1)),
            ("上一条", lambda: self.change(-1)),
            ("下一条", lambda: self.change(1)),
        ]:
            button(bar, name, cb).pack(side="left", padx=(5, 0))
        self.speed = combo(bar, ["1x", "0.5x", "0.25x", "2x"], 5)
        self.speed.pack(side="left", padx=5)
        button(bar, "重置视角", self.reset_view).pack(side="right")
        self.line = tk.Canvas(parent, bg=PANEL, height=30, highlightthickness=0, cursor="hand2")
        self.line.pack(side="bottom", fill="x", pady=(3, 5))
        for event in ("<Button-1>", "<B1-Motion>"):
            self.line.bind(event, lambda e: self.seek(int(e.x * self.total() / self.line.winfo_width())))
        self.metrics = label(parent, "左键旋转   /   右键平移   /   滚轮缩放", MUTED, 10)
        self.metrics.pack(side="bottom", fill="x", pady=4)
        self.canvas = tk.Canvas(parent, bg="#101a26", highlightthickness=0, cursor="fleur")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Configure>", lambda e: self.draw())
        for n, action in [(1, mujoco.mjtMouse.mjMOUSE_ROTATE_V), (3, mujoco.mjtMouse.mjMOUSE_MOVE_V)]:
            self.canvas.bind(f"<Button-{n}>", self.drag_start)
            self.canvas.bind(f"<B{n}-Motion>", lambda e, a=action: self.drag_move(e, a))
        for n, delta in [(4, -0.1), (5, 0.1)]:
            self.canvas.bind(f"<Button-{n}>", lambda e, d=delta: self.move(mujoco.mjtMouse.mjMOUSE_ZOOM, 0, d))
        self.root.bind("<space>", lambda e: self.toggle() if e.widget != self.listbox else None)
        self.root.bind("<Left>", lambda e: self.seek(self.index - 1))
        self.root.bind("<Right>", lambda e: self.seek(self.index + 1))

    def drag_start(self, event):
        self.canvas.focus_set()
        self.drag = event.x, event.y

    def drag_move(self, event, action):
        x, y = self.drag
        self.drag_start(event)
        h = self.canvas.winfo_height()
        self.move(action, (event.x - x) / h, (event.y - y) / h)

    def move(self, action, dx, dy):
        self.viewport.move(action, dx, dy)
        self.draw()

    def reset_view(self):
        self.viewport.reset_camera()
        self.draw()

    def total(self):
        return self.viewport.info["frames"] if self.ready else 1

    def draw(self):
        v = self.viewport
        if not v.positions:
            return
        i = self.index
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        scale = min(w / 896, h / 672)
        if scale < 0.05:
            return
        frame = Image.fromarray(v.draw(i)).resize((round(896 * scale), round(672 * scale)), Image.Resampling.BILINEAR)
        self.photo = ImageTk.PhotoImage(frame)
        self.canvas.delete("all")
        self.canvas.create_image(w // 2, h // 2, image=self.photo)
        picture(self.rgb, recording.image_at(v.episode, v.data, i), (246, 246))
        if not self.ready:
            return
        row = v.rows[i]
        values = []
        for key, title in [("recorded_tcp", "实测"), ("target", "预测"), ("sim_tcp", "仿真")]:
            x, y, z = np.array(row[key][:3]) * 1000
            values.append(f"{title}     {x:6.1f}     {y:6.1f}     {z:6.1f}")
        values.append(f"夹爪目标    {row['target'][6]:.3f}   /   5")
        self.tcp.config(text="\n".join(values))
        self.alert.config(
            text="  ·  ".join(ALERTS[f] for f in row["warnings"]) or "当前帧无告警",
            fg=AMBER if row["warnings"] else MINT,
        )
        self.metrics.config(
            text=f"帧 {i} / {self.total() - 1}    {i / recording.HZ:.2f} s     观测帧 {row['observation_frame']}     "
            f"目标变化   {row['position_step_m'] * 1000:.1f} mm   /   {np.rad2deg(row['rotation_step_rad']):.2f}°"
        )
        self.line.delete("all")
        w = self.line.winfo_width()
        self.line.create_rectangle(0, 0, w * len(v.rows) / self.total(), 30, fill=FIELD, outline="")
        for j in self.alert_frames:
            x = w * (j + 0.5) / self.total()
            self.line.create_line(x, 6, x, 24, fill=AMBER, width=2)
        x = w * (i + 0.5) / self.total()
        self.line.create_line(x, 0, x, 30, fill=MINT, width=3)

    def update_events(self):
        self.alert_list.delete(0, "end")
        self.alert_frames = []
        mode = self.events.current()
        for row in self.viewport.rows if self.ready else []:
            flags = row["warnings"]
            if mode != 2:
                flags = [f for f in flags if (f == "gripper_out_of_bounds") == (mode == 1)]
            if flags:
                self.alert_frames.append(row["frame"])
                self.alert_list.insert("end", f"{row['frame']:03d}   " + " · ".join(ALERTS[f] for f in flags))
        if self.ready:
            self.draw()

    def goto_alert(self, event):
        selection = self.alert_list.curselection()
        if selection:
            self.seek(self.alert_frames[selection[0]])

    def pause(self):
        self.playing = False
        self.play.config(text="播放")

    def toggle(self):
        if not self.ready or self.worker:
            return
        if self.playing:
            self.pause()
        else:
            if self.index == self.total() - 1:
                self.seek(0)
            self.playing = True
            self.play.config(text="暂停")
            self.deadline = time.monotonic() + 1 / recording.HZ

    def seek(self, index):
        if self.ready:
            self.pause()
            self.index = max(0, min(index, len(self.viewport.rows) - 1))
            self.draw()

    def change(self, direction):
        if self.ready and not self.worker and 0 <= self.current + direction < len(self.runs):
            self.load(self.current + direction, autoplay=self.playing)

    def load(self, index, *, autoplay):
        self.pause()
        self.ready = False
        self.current = index
        run = self.runs[index]
        self.index = 0
        self.viewport.load(run, self.output / run.name / "inspection")
        self.ready = True
        self.canvas.focus_set()
        info = self.viewport.info
        source = info["policy"]
        model = batch.MODELS.get(source.get("kind"), "LoRA Teacher" if "teacher" in source else "WebSocket")
        step = Path(source.get("teacher", source.get("artifact", ""))).name
        self.title.config(
            text=f"{index + 1} / {len(self.runs)}     {self.viewport.episode.name}    ·    {model}    {step}  {source.get('weights', '')}"
        )
        self.status.config(text="正在仿真    ·    左键旋转    右键平移    滚轮缩放    空格暂停")
        self.update_events()
        if autoplay:
            self.toggle()

    def start_batch(self):
        if self.worker:
            self.stop_worker()
            self.status.config(text="推理已取消")
            return
        selected = [self.episodes[i] for i in self.listbox.curselection()]
        if not selected or self.ckpt.current() < 0:
            messagebox.showwarning("无法开始", "请先选择模型权重和至少一条示范。")
            return
        stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
        output = self.args.output / f"{self.kind}_{stamp}"
        cmd, env = worker_command(
            self.args,
            self.kind,
            self.paths[self.ckpt.current()],
            self.weights.get(),
            int(self.stride.get()),
            selected,
            output,
        )
        self.pause()
        output.mkdir(parents=True)
        self.pending = [output / p.name for p in selected]
        self.log = output / "inference.log"
        with self.log.open("w") as logfile:
            self.worker = subprocess.Popen(cmd, cwd=BASE, env=env, stdout=logfile, stderr=subprocess.STDOUT)
        self.history.config(state="disabled")
        self.start.config(text="取消推理")
        self.status.config(text=f"正在加载 {batch.MODELS[self.kind]}    ·    共 {len(selected)} 条示范")
        self.poll_timer = self.root.after(500, self.poll)

    def poll(self):
        if not self.worker:
            return
        code = self.worker.poll()
        lines = self.log.read_text(errors="replace").splitlines()
        if code is None:
            if lines:
                started = sum((r / "manifest.json").exists() for r in self.pending)
                self.status.config(text=f"推理中    第 {max(1, started)} / {len(self.pending)} 条    {lines[-1][:100]}")
            self.poll_timer = self.root.after(500, self.poll)
            return
        self.worker = None
        self.history.config(state="normal")
        self.start.config(text="开始仿真")
        if code:
            raise RuntimeError(f"推理失败  ·  日志 {self.log}\n" + "\n".join(lines[-3:]))
        self.output = self.log.parent
        self.runs = self.pending
        self.load(0, autoplay=True)

    def stop_worker(self):
        if self.worker:
            self.root.after_cancel(self.poll_timer)
            self.worker.terminate()
            try:
                self.worker.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.worker.kill()
                self.worker.wait()
            self.worker = None
            self.history.config(state="normal")
            self.start.config(text="开始仿真")

    def show_history(self):
        if self.worker:
            return
        self.menu.delete(0, "end")
        batches = sorted(self.args.output.glob("*/inference.log"), key=lambda p: p.stat().st_mtime, reverse=True)
        for log in batches[:20]:
            runs = sorted(log.parent.glob("episode_*/manifest.json"))
            try:
                manifests = [json.loads(p.read_text()) for p in runs]
            except (OSError, ValueError):
                continue
            if not manifests or any(m.get("status") != "completed" for m in manifests):
                continue
            source = manifests[0].get("policy", {})
            kind = source.get("kind")
            if kind not in batch.MODELS:
                continue
            step = Path(source.get("teacher", source.get("artifact", ""))).name
            stamp = time.strftime("%m-%d %H:%M:%S", time.localtime(log.stat().st_mtime))
            title = f"{stamp}    {batch.MODELS[kind]}   {step}  {source.get('weights', '')}    ·    {len(runs)} 条"
            self.menu.add_command(label=title, command=lambda p=log.parent: self.open_runs(p, autoplay=False))
        if self.menu.index("end") is None:
            self.menu.add_command(label="暂无已完成的推理", state="disabled")
        self.menu.update_idletasks()
        x = self.history.winfo_rootx() + self.history.winfo_width() - self.menu.winfo_reqwidth()
        self.menu.tk_popup(x, self.history.winfo_rooty() + self.history.winfo_height())

    def open_saved(self):
        if self.worker:
            return
        selected = filedialog.askdirectory(initialdir=self.args.output, title="选择单条预测或整批结果目录")
        if selected:
            self.open_runs(Path(selected), autoplay=False)

    def open_runs(self, path, *, autoplay):
        runs = (
            [path]
            if (path / "manifest.json").exists()
            else sorted(p.parent for p in path.glob("episode_*/manifest.json"))
        )
        if not runs:
            raise ValueError("未找到预测文件 manifest.json")
        # Never modify the selected prediction directory.
        stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S_%f")
        self.output = self.args.output / f"inspect_{stamp}"
        self.runs = runs
        self.load(0, autoplay=autoplay)
        names = {run.name for run in runs} if len(runs) > 1 else {self.viewport.episode.name}
        self.select([i for i, ep in enumerate(self.episodes) if ep.name in names])
        self.stride.set(self.viewport.info["execute_steps"])
        source = self.viewport.info["policy"]
        kind = source.get("kind", "teacher" if "teacher" in source else None)
        if kind in batch.MODELS:
            self.model.set(batch.MODELS[kind])
            self.refresh()
            self.weights.set(source.get("weights", "online"))
            path = Path(source.get("teacher", source.get("artifact", "")))
            self.ckpt.set("")
            for i, candidate in enumerate(self.paths):
                if candidate.resolve() == path:
                    self.ckpt.current(i)
                    break

    def show_output(self):
        folder = self.log.parent if self.worker else self.output
        if folder.is_dir():
            subprocess.Popen(["xdg-open", str(folder)])

    def tick(self):
        self.root.after(12, self.tick)
        if not self.ready or self.worker:
            return
        v = self.viewport
        if v.steps is not None:
            v.advance(0.012)
            if v.steps is None:
                self.update_events()
                self.status.config(
                    text=f"仿真已计算 {len(v.rows)} 帧    ·    左键旋转    右键平移    滚轮缩放    空格暂停    ← → 逐帧"
                )
        if self.playing and time.monotonic() >= self.deadline:
            if self.index + 1 < len(v.rows):
                self.index += 1
                period = 1 / (recording.HZ * float(self.speed.get()[:-1]))
                self.deadline = max(self.deadline + period, time.monotonic())
                self.draw()
            elif self.index == self.total() - 1:
                if self.current + 1 < len(self.runs):
                    self.change(1)
                else:
                    self.pause()
                    self.status.config(text="本批播放完毕    ·    点击告警跳转  或选择其他示范重新仿真")

    def on_error(self, exc_type, exc, tb):
        self.pause()
        self.ready = False
        traceback.print_exception(exc_type, exc, tb)
        self.status.config(text="运行中断  请检查模型和数据目录")
        messagebox.showerror("UR5e", str(exc), parent=self.root)

    def close(self):
        self.stop_worker()
        self.viewport.close()
        self.root.destroy()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=BASE.parent / "LieSpline-DP/data/real_robot/episodes_single_camera"
    )
    parser.add_argument("--models", type=Path, default=HOME / "openpi_runs/ur5e-vap")
    parser.add_argument("--openpi", type=Path, default=BASE.parent / "openpi")
    parser.add_argument("--research", type=Path, default=BASE.parent / "openpi-spline")
    parser.add_argument("--output", type=Path, default=HOME / "openpi_runs/ur5e-sim")
    parser.add_argument("--run", type=Path, help="Open an existing prediction directory")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    root = tk.Tk()
    app = Viewer(root, args)
    root.mainloop()
