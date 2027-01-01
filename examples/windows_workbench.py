"""Optional Windows/Tk image workbench with Simplified Chinese controls.

Run from the source tree after building mdit.exe. Requires Pillow and
websocket-client. MDIT_HOME points at the executable directory and
MDIT_MODELS_DIR selects model storage. Custom presets under MDIT_HOME/presets
override the repository examples. The original Web UI needs neither package.
"""

from pathlib import Path
import atexit
import hashlib
from concurrent.futures import ThreadPoolExecutor
from resident_session import ResidentSession, Cancelled
import os, json, subprocess, secrets, time, threading, tempfile, queue, re, shutil
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import Image, ImageTk, ImageOps, ImageDraw, ImageFilter

EXAMPLES = Path(__file__).resolve().parent
R = Path(os.environ.get("MDIT_HOME", EXAMPLES.parent / "target" / "release")).resolve()
O = R / "output"
MODEL_DIR = Path(os.environ.get("MDIT_MODELS_DIR", R / "models")).resolve()
L = MODEL_DIR / "loras"
models = {
    "FLUX.3 Klein": "FLUX3-Klein",
    "Krea 2": "Krea2",
    "MOSS-Image": "MOSS",
    "Qwen-Image 2.1": "Qwen21",
}
ratios = {"1:1": 1, "4:3": 4 / 3, "3:4": 3 / 4, "16:9": 16 / 9, "9:16": 9 / 16}
files = [("图片", "*.png *.jpg *.jpeg *.webp *.bmp")]
FAST = {
    "Fun-Acc · 4 步": ("Qwen-Image-2.1-Fun-Acc-4Step.safetensors", 4),
    "加速 · 6 步": ("p_q_image_2.1_6_steps_v0.2_comfyui_bf16.safetensors", 6),
    "加速 · 8 步": ("p_q_image_2.1_8_steps_v0.1_comfyui_bf16.safetensors", 8),
    "普通 · 40 步": (None, 40),
}


def pdd(name):
    try:
        with (L / Path(name).name).open("rb") as f:
            size = int.from_bytes(f.read(8), "little")
            if 0 < size <= 1024 * 1024:
                header = json.loads(f.read(size))
                if isinstance(header, dict):
                    return (
                        header.get("__metadata__", {}).get("format")
                        == "qwenimage21_extracted_prefused_v1"
                        or "proj_out.weight" in header
                    )
    except (OSError, ValueError, AttributeError):
        pass
    return bool(re.search(r"fun[-_ ]?acc[-_ ]?4[-_ ]?steps?", Path(name).name, re.I))


def residency(model, free_mib):
    if free_mib >= 11520 and model in ("MOSS", "FLUX3-Klein"):
        return "all_resident"
    return "dit_resident" if free_mib >= 9216 else "stage_partitioned"


def choose_mode(model, session, job):
    if session.key:
        active = json.loads(session.key)
        if all(active[k] == job[k] for k in ("recipe", "models")):
            return active["residency"]
        session.unload()
    try:
        free = int(
            subprocess.check_output(
                [
                    "nvidia-smi",
                    "--id=0",
                    "--query-gpu=memory.free",
                    "--format=csv,noheader,nounits",
                ],
                timeout=3,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        )
    except (ValueError, OSError, subprocess.SubprocessError):
        free = 0
    return residency(model, free)


def rgb(path):
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def dims(m, image, side, ratio):
    if image:
        with Image.open(image) as im:
            w, h = im.size
            if im.getexif().get(274) in (5, 6, 7, 8):
                w, h = h, w
        aspect = w / h
    else:
        aspect = ratios[ratio]
    if m == "Qwen21" and str(side) in ("2K", "4K"):
        square = abs(aspect - 1) < 0.001
        longest = (
            {True: 2048, False: 2560} if side == "2K" else {True: 4096, False: 3840}
        )[square]
        short = max(256, 16 * round(longest * min(aspect, 1 / aspect) / 16))
        return (longest, short) if aspect >= 1 else (short, longest)
    side = int(side)
    if m == "Qwen21" and side not in (512, 768, 1024, 1536, 2048, 4096):
        raise ValueError("分辨率超出范围")
    w, h = side * aspect**0.5, side / aspect**0.5
    scale = min(1, (4096 if m == "Qwen21" else 1536) / max(w, h))
    return tuple(max(256, round(x * scale / 32) * 32) for x in (w, h))


def request(m, image, prompt, side, ratio="1:1", options=None):
    opts = options or {}
    mode = "i2i" if image else "t2i"
    width, height = dims(m, image, side, ratio)
    template = R / "presets" / (m + "-" + mode + ".json")
    if not template.is_file():
        slug = {
            "Qwen21": "qwen_image21",
            "MOSS": "moss_image",
            "FLUX3-Klein": "flux3_klein",
            "Krea2": "krea2",
        }[m]
        template = EXAMPLES / f"{slug}_{mode}_request.example.json"
    j = json.loads(template.read_text(encoding="utf-8-sig"))
    j["residency"] = "stage_partitioned"
    p = j["params"]
    p.update(width=width, height=height, prompt=prompt, seed=secrets.randbits(31))
    if m == "Qwen21":
        if opts.get("steps") is not None:
            p["steps"] = int(opts["steps"])
        if not 1 <= p["steps"] <= 100:
            raise ValueError("步数范围为 1 至 100")
        if opts.get("seed", "") != "":
            p["seed"] = int(opts["seed"])
            if not 0 <= p["seed"] < 2**63:
                raise ValueError("种子须为非负整数，最大 2⁶³−1")
        j["models"]["loras"] = [
            dict(path="loras/" + name, strength=float(weight))
            for name, weight in opts.get("loras", [])
        ]
        if any(pdd(x["path"]) for x in j["models"]["loras"]):
            if (
                p["steps"] != 4
                or len(j["models"]["loras"]) != 1
                or j["models"]["loras"][0]["strength"] != 1
            ):
                raise ValueError("Fun-Acc 需单独使用，固定 4 步、强度 1。")
        if image:
            p.pop("input_image", None)
            p["reference_images"] = [str(image)] + [
                str(a) for a in opts.get("extra", [])
            ]
            if len(p["reference_images"]) > 16:
                raise ValueError("千问最多 16 张参考图")
            p["mask"] = str(opts.get("mask") or "")
    elif image:
        p["ref_megapixels"] = int(side) ** 2 / 1e6
        if m == "Krea2":
            p["input_image"] = str(image)
        else:
            p["reference_images"] = [str(image)]
        if m == "FLUX3-Klein" and "<ref_image_0>" not in prompt:
            p["prompt"] = "In <ref_image_0>, " + prompt
    return j


def output_path(filename):
    # The server may group images in a per-request gallery folder.
    rel = Path(filename)
    if rel.anchor or ".." in rel.parts or ":" in filename:
        raise ValueError("Invalid gallery path")
    root = O.resolve()
    path = (root / rel).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("Invalid gallery path")
    return path


def gallery_ref(path):
    # Preserve external inputs for history replay without embedding them in PNGs.
    src = Path(path).resolve()
    if (
        src.parent == O.resolve()
        and not src.name.startswith(".")
        and ".." not in src.name
    ):
        return "output:" + src.name
    data = src.read_bytes()
    dst = O / ("mdit-ref-" + hashlib.sha256(data).hexdigest() + ".ref")
    try:
        with dst.open("xb") as out:
            out.write(data)
    except FileExistsError:
        if dst.is_symlink() or dst.read_bytes() != data:
            raise ValueError("参考图缓存不匹配")
    return "output:" + dst.name


def generate(
    m,
    image,
    prompt,
    side,
    ratio="1:1",
    options=None,
    cancel=None,
    report=None,
    session=None,
):
    if not prompt.strip():
        raise ValueError("请填写提示词")
    mode = "i2i" if image else "t2i"
    stamp = time.strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
    log = R / ("last-" + m + "-" + mode + ".log")
    O.mkdir(exist_ok=True)
    out = O / (m + "-" + mode + "-" + stamp + ".png")
    with tempfile.TemporaryDirectory(dir=R) as tmp:
        req = Path(tmp) / "request.json"
        j = request(m, image, prompt, side, ratio, options)
        if m == "Qwen21" and image:
            paths = j["params"]["reference_images"]
            for idx, src in enumerate(paths):
                with Image.open(src) as photo:
                    if (
                        photo.getexif().get(274, 1) != 1
                        or photo.format not in ("PNG", "JPEG", "WEBP")
                        or photo.mode != "RGB"
                    ):
                        dest = Path(tmp) / f"reference-{idx}.png"
                        ImageOps.exif_transpose(photo).convert("RGB").save(dest)
                        paths[idx] = str(dest)
        if session:
            p = j["params"]
            j["residency"] = choose_mode(m, session, j)
            if image:
                if "input_image" in p:
                    p["input_image"] = gallery_ref(p["input_image"])
                if "reference_images" in p:
                    p["reference_images"] = [
                        gallery_ref(v) for v in p["reference_images"]
                    ]
                if p.get("mask"):
                    p["mask"] = gallery_ref(p["mask"])

            def progress(event, body):
                if not report:
                    return
                if event == "progress" and body.get("stage") == "denoise":
                    report(
                        f"去噪 {body.get('step','')}/{body.get('total_steps',p.get('steps',''))}"
                    )
                elif event == "started":
                    report("编码与准备")

            try:
                data = session.generate(j, cancel=cancel, progress=progress)
            except Cancelled:
                raise RuntimeError("本次生成已取消") from None
            except Exception as ex:
                if any(
                    x in str(ex).lower()
                    for x in (
                        "out of memory",
                        "memory allocation",
                        "cudaerrormemoryallocation",
                    )
                ):
                    if report:
                        report("显存不足 · 本次分阶段生成")
                    return generate(
                        m, image, prompt, side, ratio, options, cancel, report
                    )
                raise RuntimeError(f"生成失败 {ex} {session.log[-500:]}") from ex
            result = output_path(data["filename"])
            with Image.open(result) as im:
                im.verify()
            return result
        cmd = [
            str(R / "mdit.exe"),
            "generate",
            "--models-dir",
            str(MODEL_DIR),
            "-r",
            str(req),
            "-o",
            str(out),
        ]
        req.write_text(json.dumps(j, ensure_ascii=False), encoding="utf8")
        with log.open("wb") as stream:
            proc = subprocess.Popen(
                cmd,
                cwd=R,
                stdout=stream,
                stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            while proc.poll() is None:
                if cancel and cancel.wait(0.3):
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait()
                        raise RuntimeError("本次生成已取消")
                elif not cancel:
                    time.sleep(0.3)
                if report:
                    lines = log.read_text("utf8", errors="replace")
                    it = re.findall(r"step (\d+/\d+)", lines)
                    report(
                        "解码保存"
                        if "[qwen21] diffusion" in lines
                        else ("去噪 " + it[-1] if it else "加载模型与编码")
                    )
        if proc.returncode or not out.is_file():
            msg = log.read_text("utf8", errors="replace")
            if "LoRA" in msg and "Error:" in msg and "LoRA" in msg.split("Error:")[-1]:
                raise RuntimeError(
                    "LoRA 不兼容，请选千问 2.1 DiT 权重。详见 " + log.name
                )
            if "memory" in msg.lower():
                raise RuntimeError(
                    "显存不足，请减少参考图、降低分辨率或关闭其他 GPU 任务。"
                )
            raise RuntimeError("生成失败，请查看 " + str(log))
        with Image.open(out) as im:
            im.verify()
        return out


class MaskEditor:
    def __init__(self, parent, source, current, save):
        self.save = save
        self.win = w = tk.Toplevel(parent)
        w.title("局部重绘 · 红色区域将被修改")
        w.transient(parent)
        w.grab_set()
        a = rgb(source)
        a.thumbnail((4096, 4096))
        self.size = a.size
        self.mask = (
            Image.open(current).convert("L").resize(self.size)
            if current
            else Image.new("L", self.size)
        )
        a.thumbnail(
            (
                min(w.winfo_screenwidth() - 100, 1000),
                min(w.winfo_screenheight() - 245, 660),
            )
        )
        self.preview = a
        self.undo = []
        self.last = None
        self.canvas = tk.Canvas(
            w, width=a.width, height=a.height, highlightthickness=0, bg="#18242f"
        )
        self.canvas.pack(pady=8)
        bar = ttk.Frame(w)
        bar.pack(padx=12, pady=6)
        self.erase = tk.BooleanVar()
        self.radius = tk.IntVar(value=22)
        self.blur = tk.IntVar(value=0)
        ttk.Checkbutton(bar, text="橡皮擦", variable=self.erase).pack(side="left")
        for title, var, limit in [("笔刷", self.radius, 100), ("羽化", self.blur, 32)]:
            ttk.Label(bar, text=title).pack(side="left", padx=(12, 3))
            tk.Scale(
                bar,
                variable=var,
                from_=0 if var is self.blur else 2,
                to=limit,
                orient="horizontal",
                length=145,
            ).pack(side="left")
        row = ttk.Frame(w)
        row.pack(pady=(0, 10))
        for text, cmd in [
            ("导入黑白蒙版", self.load),
            ("撤销", self.back),
            ("反选", self.invert),
            ("清空", self.clear),
            ("应用蒙版", self.finish),
        ]:
            ttk.Button(row, text=text, command=cmd).pack(side="left", padx=4)
        for button in (1, 3):
            self.canvas.bind(f"<ButtonPress-{button}>", self.begin)
            self.canvas.bind(f"<B{button}-Motion>", self.stroke)
        w.bind("<Control-z>", lambda e: self.back())
        self.paint()

    def record(self):
        self.undo = self.undo[-5:] + [self.mask.copy()]

    def begin(self, e):
        self.record()
        self.last = None
        self.value = 0 if self.erase.get() or e.num == 3 else 255
        self.stroke(e)

    def stroke(self, e):
        s = self.size[0] / self.preview.width
        x, y = round(e.x * s), round(e.y * s)
        r = max(1, round(self.radius.get() * s))
        brush = ImageDraw.Draw(self.mask)
        if self.last:
            brush.line([self.last, (x, y)], fill=self.value, width=2 * r)
        brush.ellipse((x - r, y - r, x + r, y + r), fill=self.value)
        self.last = (x, y)
        self.paint()

    def paint(self):
        photo = self.preview.copy()
        photo.paste(
            "#ff3440",
            (0, 0, *photo.size),
            self.mask.resize(photo.size, Image.Resampling.NEAREST).point(
                lambda x: x // 2
            ),
        )
        self.photo = ImageTk.PhotoImage(photo)
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, anchor="nw", image=self.photo)

    def back(self):
        if self.undo:
            self.mask = self.undo.pop()
            self.paint()

    def clear(self):
        self.record()
        self.mask = Image.new("L", self.size)
        self.paint()

    def invert(self):
        self.record()
        self.mask = ImageOps.invert(self.mask)
        self.paint()

    def load(self):
        f = filedialog.askopenfilename(parent=self.win, filetypes=files)
        if f:
            with Image.open(f) as im:
                a = (
                    im.getchannel("A")
                    if "A" in im.getbands() and im.getchannel("A").getextrema()[0] < 255
                    else im.convert("L")
                )
                self.record()
                self.mask = a.resize(self.size, Image.Resampling.NEAREST)
                self.paint()

    def finish(self):
        if not self.mask.getbbox():
            messagebox.showwarning(
                "空蒙版", "请先涂抹需要修改的区域。", parent=self.win
            )
            return
        mask = (
            self.mask.filter(ImageFilter.GaussianBlur(self.blur.get()))
            if self.blur.get()
            else self.mask
        )
        path = R / "masks" / ("mask-" + secrets.token_hex(8) + ".png")
        path.parent.mkdir(exist_ok=True)
        mask.save(path)
        self.save(path)
        self.win.destroy()


class Studio:
    def __init__(self, win):
        self.win = win
        win.title("mDiT   /   图像工作台")
        win.configure(bg="#f2f4f7")
        win.option_add("*Font", "{Microsoft YaHei UI} 10")
        win.minsize(840, 600)
        win.geometry("960x" + str(min(760, max(610, win.winfo_screenheight() - 115))))
        win.columnconfigure(0, weight=1)
        win.rowconfigure(3, weight=1)

        def frame(row):
            f = tk.Frame(win, bg="#f2f4f7")
            f.grid(row=row, column=0, sticky="nsew", padx=18, pady=6)
            return f

        bar = frame(0)
        self.mode = "t2i"
        self.busy = False
        self.paths = [None, None]
        self.drafts = {"i2i": "", "t2i": ""}
        self.switches = {}
        for mode, title in [("t2i", "文生图"), ("i2i", "图生图")]:
            b = tk.Button(
                bar,
                text=title,
                command=lambda m=mode: self.switch(m),
                relief="flat",
                bd=0,
                padx=22,
                pady=6,
            )
            b.pack(side="left", padx=(0, 4))
            self.switches[mode] = b
        ttk.Button(bar, text="输出文件夹", command=lambda: os.startfile(O)).pack(
            side="right"
        )
        self.reuse = ttk.Button(
            bar, text="用结果做图生图", command=self.as_ref, state="disabled"
        )
        self.reuse.pack(side="right", padx=8)
        O.mkdir(exist_ok=True)
        self.worker = ThreadPoolExecutor(max_workers=1)
        self.session = ResidentSession(R / "mdit.exe", MODEL_DIR, O)
        atexit.register(self.session.close)
        self.binding = None
        self.keep = tk.BooleanVar(value=True)
        self.keepbox = ttk.Checkbutton(
            bar, text="常驻显存", variable=self.keep, command=self.refresh
        )
        self.keepbox.pack(side="left", padx=8)
        self.free = ttk.Button(bar, text="释放显存", command=self.release)
        self.free.pack(side="left")
        opts = frame(1)

        def combo(label, values, width):
            tk.Label(opts, text=label, bg="#f2f4f7", fg="#41536a").pack(
                side="left", padx=(0, 5)
            )
            v = ttk.Combobox(opts, state="readonly", values=values, width=width)
            v.current(0)
            v.pack(side="left", padx=(0, 14), ipady=3)
            return v

        self.model = combo("模型", list(models), 17)
        self.side = combo("分辨率基准", ["768", "1024", "512"], 7)
        self.ratio = combo("画幅", list(ratios), 9)
        self.model.bind("<<ComboboxSelected>>", self.refresh)
        self.side.bind("<<ComboboxSelected>>", self.refresh)
        self.ratio.bind("<<ComboboxSelected>>", self.refresh)
        self.extra = []
        self.loras = []
        self.mask = None
        self.steps = tk.StringVar(value="40")
        self.seed = tk.StringVar()
        self.quick = ttk.Combobox(opts, values=list(FAST), state="readonly", width=16)
        self.quick.bind("<<ComboboxSelected>>", self.quick_change)
        self.tools = t = frame(2)
        for title, v in [("步数", self.steps), ("种子 (空为随机)", self.seed)]:
            ttk.Label(t, text=title, background="#f2f4f7").pack(
                side="left", padx=(0, 4)
            )
            widget = (
                ttk.Spinbox(t, from_=1, to=100, width=5, textvariable=v)
                if v is self.steps
                else ttk.Entry(t, width=13, textvariable=v)
            )
            if v is self.steps:
                self.stepfield = widget
            widget.pack(side="left", padx=(0, 10))
        self.steps.trace_add("write", self.quick_sync)
        self.adapters = ttk.Button(t, command=self.lora_dialog)
        self.adapters.pack(side="left")
        self.refs = ttk.Button(t, command=self.refs_dialog)
        self.paint = ttk.Button(t, text="局部重绘", command=self.mask_dialog)
        self.clear = ttk.Button(t, text="移除蒙版", command=self.unmask)
        view = frame(3)
        view.rowconfigure(0, weight=1)
        view.columnconfigure(1, weight=1, uniform="p")
        self.view = view
        self.box = []
        for i in (0, 1):
            b = tk.Canvas(
                view,
                bg="white",
                width=200,
                height=175,
                highlightthickness=1,
                highlightbackground="#dce1e8",
            )
            b.grid(row=0, column=i, sticky="nsew", padx=(0, 8) if not i else 0)
            b.bind("<Configure>", lambda e, k=i: self.draw(k))
            self.box.append(b)
        self.box[0].bind("<Button-1>", self.choose)
        self.box[0].configure(cursor="hand2")
        self.box[1].bind(
            "<Button-1>", lambda e: self.paths[1] and os.startfile(self.paths[1])
        )
        self.hint = tk.Label(win, bg="#f2f4f7", fg="#41536a", anchor="w")
        self.hint.grid(row=4, sticky="ew", padx=18)
        self.txt = tk.Text(
            win, wrap="word", height=4, relief="flat", padx=10, pady=9, undo=True
        )
        self.txt.grid(row=5, sticky="ew", padx=18, pady=6)
        bottom = frame(6)
        self.go = tk.Button(
            bottom,
            text="生成图片",
            command=self.start,
            bg="#184f82",
            fg="white",
            relief="flat",
            padx=28,
            pady=8,
        )
        self.go.pack(side="right")
        self.abort = ttk.Button(
            bottom, text="取消生成", state="disabled", command=lambda: self.cancel.set()
        )
        self.abort.pack(side="right", padx=8)
        self.status = tk.Label(
            bottom,
            text="输入提示词，按 Ctrl + Enter 生成",
            bg="#f2f4f7",
            fg="#344960",
            wraplength=510,
            justify="left",
        )
        self.status.pack(side="left")
        self.tasks = queue.Queue()
        self.oldratio = "1:1"
        self.switch("t2i")
        win.bind("<Control-Return>", lambda e: self.start())
        win.protocol("WM_DELETE_WINDOW", self.close)
        self.txt.focus_set()

    def release(self):
        if self.busy:
            return
        self.free.config(state="disabled")
        self.status.config(text="正在释放模型…")
        job = self.worker.submit(self.session.unload)

        def done():
            if not job.done():
                self.win.after(100, done)
                return
            if not self.busy:
                self.free.config(state="normal")
                self.status.config(
                    text=(
                        "已释放模型，下次生成时加载"
                        if not job.exception()
                        else str(job.exception())
                    )
                )

        done()

    def close(self):
        if not self.busy or messagebox.askokcancel(
            "正在生成", "取消本次生成并关闭窗口？"
        ):
            if self.busy:
                self.cancel.set()
            self.worker.submit(self.session.close)
            self.worker.shutdown(wait=False)
            self.win.destroy()

    def switch(self, mode):
        if self.busy:
            return
        if self.mode != mode:
            self.drafts[self.mode] = self.txt.get("1.0", "end-1c")
            self.txt.delete("1.0", "end")
            self.txt.insert("1.0", self.drafts[mode])
            self.txt.edit_reset()
            if self.mode == "t2i":
                self.oldratio = self.ratio.get()
        self.mode = mode
        for key, b in self.switches.items():
            b.config(
                bg="#184f82" if key == mode else "#e1e7ee",
                fg="white" if key == mode else "#304158",
            )
        if mode == "i2i":
            self.view.columnconfigure(0, weight=1, uniform="p")
            self.box[0].grid()
            self.ratio.set("跟随原图")
            self.ratio.config(state="disabled")
        else:
            self.box[0].grid_remove()
            self.view.columnconfigure(0, weight=0, uniform="")
            self.ratio.set(self.oldratio)
            self.ratio.config(state="readonly")
        self.refresh()

    def quick_sync(self, *args):
        label = "自定义步数 / LoRA"
        for title, (name, count) in FAST.items():
            if self.steps.get() == str(count) and self.loras == (
                [(name, 1.0)] if name else []
            ):
                label = title
                break
        self.quick.set(label)
        self.stepfield.config(
            state=(
                "disabled"
                if self.busy or any(pdd(n) for n, _ in self.loras)
                else "normal"
            )
        )

    def quick_change(self, e=None):
        if self.busy or self.quick.get() not in FAST:
            return
        name, steps = FAST[self.quick.get()]
        if name and not (L / name).is_file():
            self.quick_sync()
            messagebox.showerror("找不到权重", str(L / name))
            return
        self.loras = [(name, 1.0)] if name else []
        self.steps.set(str(steps))
        self.refresh()

    def refresh(self, e=None):
        m = models[self.model.get()]
        q = m == "Qwen21"
        binding = (m, self.mode, tuple(self.loras) if q else (), self.keep.get())
        if (
            self.binding is not None
            and binding != self.binding
            and self.session.key is not None
        ):
            self.release()
        self.binding = binding
        values = ["768", "1024", "512"] + (["1536", "2K", "4K"] if q else [])
        self.side.config(values=values)
        if self.side.get() not in values:
            self.side.set("768")
        if q:
            self.quick.pack(side="left", ipady=3)
            self.quick_sync()
            self.tools.grid()
            self.adapters.config(text=f"LoRA · {len(self.loras)}")
            self.refs.config(
                text=f"参考图 · {1+len(self.extra) if self.paths[0] else 0}/16"
            )
            for b in (self.refs, self.paint, self.clear):
                if self.mode == "i2i" and (b != self.clear or self.mask):
                    b.pack(side="left", padx=(6, 0))
                else:
                    b.pack_forget()
        else:
            self.tools.grid_remove()
            self.quick.pack_forget()
        if self.mode == "i2i":
            self.draw(0)
        backend = "mDiT · 千问原生 CUDA" if m == "Qwen21" else "mDiT · CUDA"
        if self.mode == "t2i":
            j = request(m, None, "", self.side.get(), self.ratio.get())
            p = j.get("params", j)
            msg = f"{p['width']} × {p['height']}    描述想生成的画面"
        else:
            msg = (
                "点击左侧选择底图，描述目标画面"
                if m == "Krea2"
                else "点击左侧选图或换图，描述修改要求"
            )
        if self.mode == "i2i" and q and self.paths[0]:
            w, h = dims(m, self.paths[0], self.side.get(), None)
            msg = f"{w} × {h}    图 1 为底图，按图号描述修改要求" + (
                "，仅重绘红色区域" if self.mask else ""
            )
        self.hint.config(text=backend + "     /     " + msg)

    def draw(self, i):
        b = self.box[i]
        w, h = b.winfo_width(), b.winfo_height()
        if min(w, h) < 10:
            return
        b.delete("all")
        if not self.paths[i]:
            b.create_text(
                w / 2,
                h / 2,
                text=["＋  选择参考图", "生成结果将在这里显示"][i],
                fill="#64768d",
            )
            return
        try:
            with Image.open(self.paths[i]) as im:
                im.draft("RGB", (w, h))
                pic = ImageOps.exif_transpose(im).convert("RGB")
                pic.thumbnail((w - 6, h - 6), Image.Resampling.LANCZOS)
            if i == 0 and self.mask and models[self.model.get()] == "Qwen21":
                with Image.open(self.mask) as mask:
                    pic.paste(
                        "#ff3440",
                        (0, 0, *pic.size),
                        mask.convert("L").resize(pic.size).point(lambda v: v // 2),
                    )
            b.pic = ImageTk.PhotoImage(pic)
            b.create_image(w / 2, h / 2, image=b.pic)
        except OSError:
            self.paths[i] = None
            b.create_text(w / 2, h / 2, text="无法打开图片，请重新选择")

    def choose(self, e=None):
        if self.busy:
            return
        multi = models[self.model.get()] == "Qwen21"
        fs = (
            filedialog.askopenfilenames(initialdir=O, filetypes=files)
            if multi
            else [filedialog.askopenfilename(initialdir=O, filetypes=files)]
        )
        if not fs or not fs[0]:
            return
        if len(fs) > 16:
            messagebox.showwarning("数量超限", "最多 16 张参考图")
            return
        try:
            for f in fs:
                rgb(f)
        except Exception as ex:
            messagebox.showerror("无法打开图片", str(ex))
            return
        self.paths[0] = Path(fs[0])
        self.extra = list(map(Path, fs[1:]))
        self.mask = None
        self.refresh()

    def as_ref(self):
        if self.paths[1] and not self.busy:
            self.mask = None
            self.extra = []
            self.paths[0] = self.paths[1]
            self.switch("i2i")
            self.draw(0)
            self.txt.focus_set()

    def start(self):
        if self.busy:
            return
        prompt = self.txt.get("1.0", "end").strip()
        src = self.paths[0] if self.mode == "i2i" else None
        if self.mode == "i2i" and not src:
            self.status.config(text="请先选择参考图")
            return
        if not prompt:
            self.status.config(text="请先输入提示词")
            return
        self.cancel = threading.Event()
        self.stage = "加载模型"
        self.abort.config(state="normal")
        opts = dict(
            extra=self.extra.copy(),
            mask=self.mask,
            loras=self.loras.copy(),
            steps=self.steps.get(),
            seed=self.seed.get().strip(),
        )
        args = (
            models[self.model.get()],
            src,
            prompt,
            self.side.get(),
            self.ratio.get(),
            opts,
            self.cancel,
            lambda stage: setattr(self, "stage", stage),
        )
        self.busy = True
        self.begin = time.monotonic()
        for widget in [
            self.model,
            self.side,
            self.ratio,
            self.go,
            self.reuse,
            self.quick,
            self.keepbox,
            self.free,
            *self.tools.winfo_children(),
            *self.switches.values(),
        ]:
            widget.config(state="disabled")
        session = self.session if self.keep.get() else None

        def work():
            try:
                self.tasks.put(generate(*args, session=session))
            except Exception as e:
                self.tasks.put(str(e))

        self.worker.submit(work)
        self.poll()

    def poll(self):
        secs = time.monotonic() - self.begin
        if self.tasks.empty():
            self.status.config(
                text=f"{self.model.get()}   ·   {self.stage}   {secs:.0f} 秒"
            )
            self.win.after(350, self.poll)
            return
        result = self.tasks.get()
        self.busy = False
        self.abort.config(state="disabled")
        for b in [
            self.go,
            self.keepbox,
            self.free,
            *self.tools.winfo_children(),
            *self.switches.values(),
        ]:
            b.config(state="normal")
        self.model.config(state="readonly")
        self.side.config(state="readonly")
        if self.mode == "t2i":
            self.ratio.config(state="readonly")
        if isinstance(result, Path):
            self.paths[1] = result
            self.draw(1)
            self.box[1].config(cursor="hand2")
            mode = (
                "模型常驻"
                if self.session.key
                and json.loads(self.session.key)["residency"] != "stage_partitioned"
                else "分阶段"
            )
            self.status.config(
                text=f"{self.model.get()}   ·   {mode}   ·   已保存   {secs:.1f} 秒"
            )
        else:
            self.status.config(text=result[:110])
        self.quick.config(state="readonly")
        self.quick_sync()
        if self.paths[1]:
            self.reuse.config(state="normal")

    def refs_dialog(self):
        if self.busy:
            return
        w = tk.Toplevel(self.win)
        w.title("千问 · 参考图顺序")
        w.transient(self.win)
        w.grab_set()
        items = ([self.paths[0]] + self.extra) if self.paths[0] else []
        ttk.Label(
            w, text="图 1 是底图，决定画幅和蒙版。提示词可以按图号指定内容。"
        ).pack(pady=10)
        body = ttk.Frame(w)
        body.pack(padx=14)
        box = tk.Listbox(body, width=42, height=10, exportselection=False)
        box.pack(side="left")
        pic = ttk.Label(body)
        pic.pack(side="left", padx=6)

        def show(e=None):
            if box.curselection():
                a = rgb(items[box.curselection()[0]])
                a.thumbnail((230, 210))
                pic.photo = ImageTk.PhotoImage(a)
                pic.config(image=pic.photo)
            else:
                pic.config(image="")

        def refresh(i=0):
            box.delete(0, "end")
            for k, p in enumerate(items):
                box.insert("end", f"图 {k+1}   {p.name}")
            if items:
                i = max(0, min(i, len(items) - 1))
                box.selection_set(i)
                box.see(i)
            show()

        def insert(replace=False):
            paths = filedialog.askopenfilenames(parent=w, filetypes=files)
            if not paths:
                return
            start = (
                box.curselection()[0] if replace and box.curselection() else len(items)
            )
            end = min(start + 1, len(items))
            if len(items) + len(paths) - end + start > 16:
                messagebox.showwarning("数量超限", "最多可用 16 张参考图。", parent=w)
                return
            try:
                for f in paths:
                    rgb(f)
            except Exception as ex:
                messagebox.showerror("无法打开图片", str(ex), parent=w)
                return
            items[start:end] = list(map(Path, paths))
            refresh(start)

        def move(delta):
            if not box.curselection():
                return
            i = box.curselection()[0]
            p = items.pop(i)
            if delta is not None:
                i = max(0, min(i + delta, len(items)))
                items.insert(i, p)
            refresh(i)

        def apply():
            first = items[0] if items else None
            if first != self.paths[0]:
                self.mask = None
            self.paths[0] = first
            self.extra = items[1:]
            self.draw(0)
            self.refresh()
            w.destroy()

        bar = ttk.Frame(w)
        bar.pack(pady=12, padx=8)
        for label, cmd in [
            ("添加多张", insert),
            ("替换", lambda: insert(True)),
            ("上移", lambda: move(-1)),
            ("下移", lambda: move(1)),
            ("移除", lambda: move(None)),
            ("应用", apply),
        ]:
            ttk.Button(bar, text=label, command=cmd).pack(side="left", padx=3)
        box.bind("<<ListboxSelect>>", show)
        refresh()

    def mask_dialog(self):
        if self.busy:
            return
        if not self.paths[0]:
            messagebox.showinfo("局部重绘", "先选择一张底图。")
            return

        def apply(path):
            self.mask = path
            self.draw(0)
            self.refresh()

        MaskEditor(self.win, self.paths[0], self.mask, apply)

    def unmask(self):
        if not self.busy:
            self.mask = None
            self.draw(0)
            self.refresh()

    def lora_dialog(self):
        if self.busy:
            return
        w = tk.Toplevel(self.win)
        w.title("千问 2.1 · DiT LoRA")
        w.transient(self.win)
        w.grab_set()
        ttk.Label(w, text="勾选启用，可叠加。加速 LoRA 建议每次只选择一种。").pack(
            padx=16, pady=10, anchor="w"
        )
        rows = ttk.Frame(w)
        rows.pack(padx=14)
        settings = {}

        def add(name):
            if name in settings:
                return
            idx = len(settings)
            on = tk.BooleanVar(value=name in dict(self.loras))
            scale = tk.StringVar(value=str(dict(self.loras).get(name, 1.0)))
            settings[name] = (on, scale)

            def exclusive():
                if on.get():
                    for other, (flag, _) in settings.items():
                        if name != other and (pdd(name) or pdd(other)):
                            flag.set(False)

            ttk.Checkbutton(rows, text=name, variable=on, command=exclusive).grid(
                row=idx, column=0, sticky="w", pady=4
            )
            ttk.Spinbox(
                rows,
                state="disabled" if pdd(name) else "normal",
                from_=-4,
                to=4,
                increment=0.05,
                width=7,
                textvariable=scale,
            ).grid(row=idx, column=1, padx=8)

        for name, _ in self.loras:
            add(name)
        for f in sorted(L.rglob("*.safetensors")):
            if re.search("qwen|q_image|qi21", f.name, re.I):
                add(f.relative_to(L).as_posix())

        def browse():
            fs = filedialog.askopenfilenames(
                parent=w, initialdir=L, filetypes=[("LoRA", "*.safetensors")]
            )
            for f in fs:
                p = Path(f).resolve()
                if not p.is_relative_to(L.resolve()):
                    target = L / "Qwen21" / p.name
                    target.parent.mkdir(exist_ok=True)
                    if target.exists():
                        messagebox.showerror(
                            "同名文件",
                            "D 盘已有同名文件，请直接选择该文件或改名后再导入。",
                            parent=w,
                        )
                        continue
                    if not messagebox.askyesno(
                        "导入权重", f"复制到 {target} 并保留原文件？", parent=w
                    ):
                        continue
                    shutil.copy2(p, target)
                    p = target
                name = p.relative_to(L).as_posix()
                add(name)
                settings[name][0].set(True)

        def apply():
            try:
                data = [
                    (name, float(scale.get()))
                    for name, (on, scale) in settings.items()
                    if on.get()
                ]
                if len(data) > 8 or any(not -4 <= v <= 4 for _, v in data):
                    raise ValueError()
            except ValueError:
                messagebox.showerror(
                    "检查参数",
                    "最多启用 8 个 LoRA，每个强度在 -4 到 4 之间。",
                    parent=w,
                )
                return
            if any(pdd(n) for n, v in data) and len(data) > 1:
                messagebox.showerror("检查参数", "Fun-Acc 需单独启用。", parent=w)
                return
            self.loras = [x for x in data if x[1] != 0]
            if len(self.loras) == 1:
                found = re.search(r"(\d+)[_ -]?steps?", self.loras[0][0], re.I)
                if pdd(self.loras[0][0]):
                    self.steps.set("4")
                elif found and 1 <= int(found.group(1)) <= 100:
                    self.steps.set(found.group(1))
            if not self.loras:
                self.steps.set("40")
            self.refresh()
            w.destroy()

        ttk.Label(
            w, text="Fun-Acc 固定 4 步、强度 1，单独使用。关闭所有 LoRA 恢复 40 步。"
        ).pack(pady=8, anchor="w", padx=16)
        row = ttk.Frame(w)
        row.pack(padx=14, pady=10, fill="x")
        ttk.Button(row, text="从文件添加", command=browse).pack(side="left")
        ttk.Button(
            row,
            text="全部关闭",
            command=lambda: [v[0].set(False) for v in settings.values()],
        ).pack(side="left", padx=4)
        ttk.Button(row, text="应用", command=apply).pack(side="right")


def main():
    import sys

    win = tk.Tk()
    if not (R / "mdit.exe").is_file():
        messagebox.showerror("mDiT", f'找不到 {R / "mdit.exe"}，请设置 MDIT_HOME。')
        win.destroy()
        return
    app = Studio(win)
    if "--qwen" in sys.argv:
        app.model.set("Qwen-Image 2.1")
        if "--edit" in sys.argv:
            app.switch("i2i")
        if len(sys.argv) > 3 and Path(sys.argv[3]).is_file():
            app.paths[0] = Path(sys.argv[3])
        app.refresh()
    win.mainloop()


if __name__ == "__main__":
    main()
