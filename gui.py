"""Tkinter桌面界面：负责选图、显示过程和结果，算法在 omr.py。

耗时图像处理放到后台线程，主线程更新窗口，避免点击识别后界面卡住。
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

from PIL import Image, ImageTk

from omr import ROOT, STATUS, load_templates, process_file
from reporting import write_report


class OMRWindow:
    """界面控件、输入状态与识别任务的统一管理。"""
    def __init__(self, root: tk.Tk):
        self.root = root
        self.templates = load_templates()
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.result = None
        self.busy = False
        self.report = None
        self.output = None
        self.photo = None
        self.preview_job = None
        self.active_inputs = None
        self.pending_output = None
        root.title("答题卡自动识别与评分 · Python / OpenCV")
        root.geometry("1280x850")
        root.minsize(1000, 650)
        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TButton", padding=7)
        style.configure("Title.TLabel", font=("Microsoft YaHei UI", 19, "bold"))
        style.configure("Result.TLabel", font=("Microsoft YaHei UI", 12, "bold"))
        main = ttk.Frame(root, padding=16)
        main.pack(fill="both", expand=True)
        ttk.Label(main, text="答题卡自动识别与评分", style="Title.TLabel").pack(anchor="w")
        ttk.Label(main, text="几何校正  →  直方图阈值分割  →  填涂识别  →  自动评分").pack(anchor="w", pady=(3, 14))
        controls = ttk.Frame(main)
        controls.pack(fill="x")
        self.template = tk.StringVar(value="card1")
        ttk.Label(controls, text="版式").pack(side="left")
        combo = ttk.Combobox(controls, textvariable=self.template, values=list(self.templates), width=9, state="readonly")
        combo.pack(side="left", padx=6)
        combo.bind("<<ComboboxSelected>>", self.change_template)
        ttk.Button(controls, text="载入对应样例", command=self.load_example).pack(side="left", padx=4)
        ttk.Button(controls, text="选择照片…", command=self.choose_image).pack(side="left", padx=4)
        self.policy = tk.StringVar(value="strict")
        ttk.Radiobutton(controls, text="严格填涂", variable=self.policy, value="strict").pack(side="left", padx=(16, 5))
        ttk.Radiobutton(controls, text="兼容浅痕", variable=self.policy, value="lenient").pack(side="left")
        ttk.Button(controls, text="开始识别与评分", command=self.run).pack(side="right")
        answer_bar = ttk.Frame(main)
        answer_bar.pack(fill="x", pady=9)
        ttk.Label(answer_bar, text="标准答案").pack(side="left")
        self.answers = tk.StringVar(value=self.templates["card1"]["answer_key"])
        ttk.Entry(answer_bar, textvariable=self.answers, width=28, font=("Consolas", 12)).pack(side="left", padx=8)
        ttk.Label(answer_bar, text="满分100分，各题等分；浅痕和稀疏笔画需复核。").pack(side="left")
        self.path = tk.StringVar(value=str(ROOT / "data" / "card1.png"))
        ttk.Entry(main, textvariable=self.path).pack(fill="x", pady=(0, 8))
        self.status = tk.StringVar(value="已载入答题卡1，点击“开始识别与评分”。")
        ttk.Label(main, textvariable=self.status, style="Result.TLabel").pack(anchor="w", pady=6)
        pane = ttk.Panedwindow(main, orient="horizontal")
        pane.pack(fill="both", expand=True)
        image_frame = ttk.Frame(pane)
        pane.add(image_frame, weight=3)
        self.stage = tk.StringVar(value="09_graded")
        stages = ttk.Frame(image_frame)
        stages.pack(fill="x")
        for label, name in [("定位", "01_corners"), ("校正", "02_rectified"), ("归一化", "04_normalized"),
                            ("二值分割", "05_binary"), ("直方图", "07_histogram"), ("评分", "09_graded")]:
            ttk.Radiobutton(stages, text=label, variable=self.stage, value=name, command=self.show_stage).pack(side="left")
        self.preview = ttk.Label(image_frame, anchor="center")
        self.preview.pack(fill="both", expand=True, pady=8)
        table_frame = ttk.Frame(pane)
        pane.add(table_frame, weight=2)
        columns = ("number", "answer", "key", "points", "state")
        self.table = ttk.Treeview(table_frame, columns=columns, show="headings", height=22)
        for column, title, width in zip(columns, ["题号", "识别", "标准", "得分", "状态"], [50, 55, 55, 55, 210]):
            self.table.heading(column, text=title)
            self.table.column(column, width=width, anchor="center")
        self.table.tag_configure("review", background="#fff1d2")
        self.table.tag_configure("wrong", foreground="#b13434")
        scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.table.yview)
        self.table.configure(yscrollcommand=scroll.set)
        self.table.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")
        bottom = ttk.Frame(main)
        bottom.pack(fill="x", pady=(8, 0))
        ttk.Button(bottom, text="打开离线详细报告", command=self.open_report).pack(side="left")
        ttk.Label(bottom, text="绿：正确   红：错误   蓝：标准答案   橙：待复核").pack(side="right")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.show_image(Path(self.path.get()))
        for variable in (self.template, self.path, self.answers, self.policy):
            variable.trace_add("write", self.inputs_changed)

    def input_signature(self):
        """记录一次任务使用的输入，防止处理过程中切卡后显示旧成绩。"""
        return (self.path.get(), self.template.get(), self.answers.get(), self.policy.get())

    def clear_result(self):
        """输入改变或识别失败后，清除之前的成绩、报告和中间图入口。"""
        self.result = None
        self.report = None
        self.output = None
        self.table.delete(*self.table.get_children())
        self.stage.set("")

    def inputs_changed(self, *_args):
        # 短暂延迟预览，避免用户输入文件路径时每个字符都触发读图。
        self.clear_result()
        self.status.set("输入已更改，请点击“开始识别与评分”。")
        if self.preview_job is not None:
            self.root.after_cancel(self.preview_job)
        self.preview_job = self.root.after(150, self.refresh_input_preview)

    def refresh_input_preview(self):
        if self.preview_job is not None:
            self.root.after_cancel(self.preview_job)
            self.preview_job = None
        self.show_image(Path(self.path.get()))

    def change_template(self, _event=None):
        # 内置样例随版式同步切图；自选照片保留，由用户选择匹配的模板。
        current = Path(self.path.get()).resolve()
        examples = {(ROOT / "data" / f"{name}.png").resolve() for name in self.templates}
        if current in examples:
            self.path.set(str(ROOT / "data" / f"{self.template.get()}.png"))
        self.answers.set(self.templates[self.template.get()]["answer_key"])
        self.refresh_input_preview()
        self.status.set(f"当前版式：{self.template.get()}；照片：{Path(self.path.get()).name}。请开始识别。")

    def load_example(self):
        self.path.set(str(ROOT / "data" / f"{self.template.get()}.png"))
        self.answers.set(self.templates[self.template.get()]["answer_key"])
        self.refresh_input_preview()

    def choose_image(self):
        path = filedialog.askopenfilename(title="选择答题卡照片", filetypes=[("图片", "*.png *.jpg *.jpeg *.bmp *.tif *.webp"), ("所有文件", "*.*")])
        if path:
            self.path.set(path)
            self.refresh_input_preview()

    def run(self):
        """点击识别：保存输入快照，将核心处理提交给后台线程。"""
        if self.busy:
            return
        self.clear_result()
        self.refresh_input_preview()
        self.busy = True
        self.active_inputs = self.input_signature()
        path, template, answers, policy = self.active_inputs
        self.pending_output = ROOT / "outputs" / "gui" / template
        self.status.set("正在处理：定位、透视校正、阈值分割与评分…")
        future = self.pool.submit(process_file, path, template, self.pending_output, answers, policy)
        self.root.after(100, lambda: self.poll(future))

    def poll(self, future):
        """每100毫秒检查后台任务；完成后在主线程更新表格和预览。"""
        if not future.done():
            self.root.after(100, lambda: self.poll(future))
            return
        self.busy = False
        if self.input_signature() != self.active_inputs:
            # 输入与提交任务时不一致，丢弃旧任务结果，要求重新识别。
            self.clear_result()
            self.status.set("处理期间输入已改变，请对当前照片重新识别。")
            return
        try:
            result = future.result()
            report = write_report(self.pending_output, [result], [""])
        except Exception as exc:
            self.clear_result()
            self.status.set("识别失败，请检查模板与照片。")
            messagebox.showerror("无法处理", f"版式：{self.template.get()}\n照片：{self.path.get()}\n\n{exc}")
            return
        self.result = result
        self.report = report
        self.output = self.pending_output
        r = self.result
        review = "、".join(map(str, r["review_questions"])) or "无"
        self.status.set(f"{r['score']:g}/100分{'（暂定）' if r['provisional'] else ''}  |  "
                        f"答对 {r['correct_count']}/{r['question_count']}  |  待复核：{review}")
        self.table.delete(*self.table.get_children())
        for q in r["questions"]:
            self.table.insert("", "end", values=(q["number"], q["answer"] or ("空白" if q["status"] == "blank" else "?"),
                                                   q["standard"], f"{q['points']:g}", STATUS[q["status"]]),
                              tags=("review",) if q["needs_review"] else (() if q["correct"] else ("wrong",)))
        self.stage.set("09_graded")
        self.show_stage()

    def show_stage(self):
        """切换显示定位、校正、分割、直方图或评分标注图。"""
        if self.result is not None and self.output:
            path = self.output / f"{self.stage.get()}.png"
            if path.is_file():
                self.show_image(path)

    def show_image(self, path: Path):
        try:
            with Image.open(path) as source:
                image = source.convert("RGB")
                image.thumbnail((650, 570), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(image)
            self.preview.configure(image=self.photo)
        except (OSError, ValueError) as exc:
            self.photo = None
            self.preview.configure(image="", text="无法加载当前照片")
            self.status.set(str(exc))

    def open_report(self):
        if self.report:
            webbrowser.open(self.report.resolve().as_uri())
        else:
            messagebox.showinfo("尚无报告", "请先完成一次识别。")

    def close(self):
        if self.preview_job is not None:
            self.root.after_cancel(self.preview_job)
        self.pool.shutdown(wait=False, cancel_futures=True)
        self.root.destroy()


def launch():
    root = tk.Tk()
    OMRWindow(root)
    root.mainloop()


if __name__ == "__main__":
    launch()
