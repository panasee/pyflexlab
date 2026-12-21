"""Stand-alone Qt event loop. No PyFlexLab imports, instrument access or RPC listener."""
import json
import math
import os
from pathlib import Path
import sys
from threading import Thread

from PyQt6 import QtCore as C, QtWidgets as W


QUOTAS = {
    "max_rounds": "常规轮次上限", "max_remeasures": "每轮补测次数", "max_points": "单轮点数上限",
    "min_interval_s": "最短间隔 (s)", "max_wait_s": "计划等待上限 (s)",
    "heartbeat_s": "心跳间隔 (s)", "disconnect_s": "失联超时 (s)", "stall_s": "无进展超时 (s)",
}
READS = {"temperature": "温度", "field": "磁场", "angle": "角度", "volt": "电压", "lockin": "X / Y / R / θ"}
CHOICES = {
    "smu": [("电压源 · 测电流", "volt"), ("电流源 · 测电压", "curr"), ("两种模式均授权", "both")],
    "B2902B": [("电压源 · 测电流", "volt"), ("电流源 · 测电压", "curr")],
    "6221": [("直流", "dc"), ("正弦波", "sine"), ("方波", "square"), ("斜坡波", "ramp")],
    "lockin": [("仅读取", "read"), ("读取及正弦输出", "sine")],
    "read": [("仅读取", "read")],
}
OUTPUT = {"off": "已关断", "logical_off": "逻辑关闭 · 仍有残余输出",
          "read_only": "仅读取", "on": "输出中", "unknown": "输出未知"}


def text_label(text="", style=""):
    label = W.QLabel(text)
    label.setTextFormat(C.Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    if style:
        label.setObjectName(style)
    return label


def button(title, slot, style=""):
    widget = W.QPushButton(title)
    widget.clicked.connect(slot)
    widget.setObjectName(style)
    return widget


def form_page():
    page = W.QWidget()
    form = W.QFormLayout(page)
    form.setFieldGrowthPolicy(W.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
    form.setVerticalSpacing(9)
    return page, form


def scroll(page):
    box = W.QScrollArea()
    box.setStyleSheet("QScrollArea > QWidget > QWidget { background:white; }")
    box.setWidgetResizable(True)
    box.setWidget(page)
    box.setFrameShape(W.QFrame.Shape.NoFrame)
    return box


def number(edit, title, integer=False):
    try:
        value = (int if integer else float)(edit.text().strip())
        if math.isfinite(value):
            return value
    except (ValueError, OverflowError):
        pass
    raise ValueError(f"{title} 需要填写有效的{'整数' if integer else '数值'}")


class ModeFields(W.QGroupBox):
    def __init__(self, row, mode, choice):
        lockin = row["kind"] == "lockin"
        wave = row["kind"] == "6221" and choice != "dc"
        smu = row["kind"] == "smu"
        unit = "V RMS" if lockin else "A 峰值" if wave else "V" if mode == "volt" else "A"
        super().__init__(("电压源" if mode == "volt" else "电流源") + "  ·  " + unit)
        self.inputs = {}
        self.flags = {}
        self.fixed = {}
        form = W.QFormLayout(self)

        def add(key, title, optional=""):
            edit = W.QLineEdit()
            edit.setPlaceholderText(optional or "必填")
            self.inputs[key] = (edit, title, bool(optional))
            form.addRow(title, edit)

        def flag(key, title):
            self.flags[key] = W.QCheckBox(title)
            form.addRow(self.flags[key])

        add("lower", f"下限 ({unit})")
        add("upper", f"上限 ({unit})")
        add("max_step", f"最大步长 ({unit})", "留空按库规则计算，预览时核对" if smu else "")
        if not lockin:
            add("compliance", "限流 (A)" if mode == "volt" else "限压 (V)")
        if smu:
            add("change_threshold", f"有效变化阈值 ({unit})",
                "模拟表可留空" if row["model"] == "SimMeter" else "")
        if row["kind"] == "6221":
            self.fixed["waveform"] = choice
        if wave or lockin:
            add("frequency", "固定频率 (Hz)")
        if choice in ("square", "ramp"):
            add("duty", "占空比 / 斜坡比例 (%)")
        if row["model"] == "SR860":
            add("offset", "固定偏置 (V)")
        add("call_hold_s", "操作间保持上限 (s)", "留空则加源调用结束时关闭")
        if smu:
            add("hold_value", f"轮间保持值 ({unit})", "默认回零并关闭")
            add("hold_s", "轮间保持上限 (s)", "与保持值一起填写")
        flag("transition", "允许在零与扫描边界之间过渡")
        if lockin:
            flag("allow_no_compliance", "确认无电流保护")
            flag("allow_residual", "接受逻辑关闭后仍有残余输出")
        if smu and mode in row["unsupported"]:
            form.addRow(text_label("保护查询不可用依据 · " + row["unsupported"][mode]))
            flag("allow_unknown_trip", "特别允许无法核实保护触发状态")

    def values(self):
        spec = self.fixed.copy()
        for key, (edit, title, optional) in self.inputs.items():
            if edit.text().strip() or not optional:
                spec[key] = number(edit, title)
        spec.update({key: box.isChecked() for key, box in self.flags.items()})
        return spec


class InstrumentForm(W.QWidget):
    def __init__(self, row):
        super().__init__()
        self.row = row
        self.layout_box = W.QVBoxLayout(self)
        self.layout_box.addWidget(text_label(row["name"] + "   /   " + row["model"], "heading"))
        kind = row["kind"]
        if kind == "unsupported":
            self.layout_box.addWidget(text_label("当前没有可用的 Agent 适配器，无法交接。"))
            self.layout_box.addStretch()
            return
        details = list(row["addresses"])
        if row["channel"] is not None:
            details.append(f"CH {row['channel']}")
        if row["read"]:
            details.append("读取 " + READS.get(row["read"], row["read"]))
        self.layout_box.addWidget(text_label("   ·   ".join(details), "muted"))
        page, form = form_page()
        self.layout_box.addWidget(page)
        self.choice = W.QComboBox()
        choices = CHOICES[kind]
        if len(choices) > 1:
            self.choice.addItem("请选择授权模式", None)
        for title, key in choices:
            self.choice.addItem(title, key)
        form.addRow("操作权限", self.choice)
        if kind == "lockin":
            self.unit = W.QComboBox()
            self.unit.addItems(["请选择输入单位", "V", "A"])
            form.addRow("锁相输入", self.unit)
        self.evidence = text_label()
        self.layout_box.addWidget(self.evidence)
        self.layout_box.addStretch()
        self.fields = {}
        self.choice.currentIndexChanged.connect(self.rebuild)
        self.rebuild()

    def rebuild(self):
        for widget in self.fields.values():
            widget.setParent(None)
            widget.deleteLater()
        self.fields = {}
        choice = self.choice.currentData()
        keys = ["volt", "curr"] if choice == "both" else [choice] if choice else []
        if self.row["model"] in ("SimMeter", "SimITC", "SimMag"):
            self.evidence.setText("模拟设备 · 无需真机验收")
        else:
            self.evidence.setText("\n".join(
                f"验收记录 · {k}   {self.row['acceptance'].get(k, '缺失，请在 Notebook 提供')}"
                for k in keys))
        for key in keys:
            if key == "read":
                continue
            if self.row["kind"] == "6221":
                mode = "curr"
            elif self.row["kind"] == "lockin":
                mode = "volt"
            else:
                mode = key
            widget = ModeFields(self.row, mode, key)
            self.fields[mode] = widget
            self.layout_box.insertWidget(self.layout_box.count() - 1, widget)

    def limits(self):
        if not self.choice.currentData():
            raise ValueError("请选择授权模式")
        limits = dict(modes={mode: fields.values() for mode, fields in self.fields.items()})
        if self.row["kind"] == "lockin":
            if self.unit.currentIndex() == 0:
                raise ValueError("请确认锁相输入单位")
            limits["input_unit"] = self.unit.currentText()
        return limits


class Window(W.QMainWindow):
    def __init__(self, send):
        super().__init__()
        self.send = send
        self.setWindowTitle("PyFlexLab  ·  Agent 授权")
        self.resize(1020, 790)
        self.setMinimumSize(800, 545)
        self.live = self.pending = self.closing = self.polling = self.fault = False
        self.file = None
        self.forms = []
        self.setStyleSheet("""
            QWidget { color:#172f43; font-size:14px; }
            QMainWindow, QScrollArea { background:#f2f6fa; }
            QLabel#heading { font-size:19px; font-weight:600; }
            QLabel#muted { color:#4e687e; }
            QLabel#state { font-weight:600; color:#086660; background:#daefec;
                padding:7px 12px; border-radius:6px; }
            QLineEdit, QComboBox, QListWidget, QPlainTextEdit, QTabWidget::pane {
                background:white; border:1px solid #c5d3df; border-radius:5px; padding:5px; }
            QGroupBox { font-weight:600; border:1px solid #c5d3df; border-radius:7px;
                padding:12px 5px 4px; margin-top:12px; }
            QGroupBox::title { subcontrol-origin:margin; left:12px; }
            QListWidget::item { padding:9px 4px; border-radius:5px; }
            QListWidget::item:selected { background:#dcecf8; color:#103b62; }
            QPushButton { background:white; border:1px solid #bccedb; border-radius:6px;
                padding:8px 13px; font-weight:600; }
            QPushButton:hover { border-color:#11766f; }
            QPushButton#grant { background:#076961; color:white; }
            QPushButton#stop { background:#b32e32; color:white; }
            QPushButton:disabled, QPushButton#stop:disabled, QPushButton#grant:disabled {
                background:#e4ebf1; color:#687a89; border:1px solid #dae3eb; }
            QTabBar::tab { padding:9px 16px; background:#e6edf4; border:none; }
            QTabBar::tab:selected { background:white; color:#076961; font-weight:600; }
        """)
        body = W.QWidget()
        self.setCentralWidget(body)
        layout = W.QVBoxLayout(body)
        layout.setContentsMargins(19, 16, 19, 15)
        layout.setSpacing(12)
        top = W.QHBoxLayout()
        self.project = text_label("连接控制端…", "heading")
        top.addWidget(self.project, 1)
        self.state = text_label("等待仪器列表", "state")
        self.state.setWordWrap(False)
        top.addWidget(self.state)
        layout.addLayout(top)

        self.tabs = W.QTabWidget()
        layout.addWidget(self.tabs, 1)
        setup = W.QWidget()
        self.tabs.addTab(setup, "仪器授权")
        row = W.QHBoxLayout(setup)
        sidebar = W.QVBoxLayout()
        self.refresh = button("刷新已加载仪器", self.refresh_devices)
        sidebar.addWidget(self.refresh)
        self.devices = W.QListWidget()
        self.devices.setMinimumWidth(220)
        sidebar.addWidget(self.devices)
        sidebar.addWidget(text_label("勾选要交接的仪器，点击名称编辑权限。刷新会重置表单。", "muted"))
        row.addLayout(sidebar, 1)
        self.stack = W.QStackedWidget()
        self.stack.addWidget(text_label("当前没有已加载的仪器。请在原 Notebook 加载后刷新。"))
        row.addWidget(self.stack, 2)
        self.devices.currentRowChanged.connect(lambda i: self.stack.setCurrentIndex(i + 1))
        self.quotas, self.quota_form = form_page()
        self.inputs = {}
        self.tabs.addTab(scroll(self.quotas), "会话设置")
        self.monitor = W.QPlainTextEdit()
        self.monitor.setReadOnly(True)
        self.monitor.setPlaceholderText("授权后显示心跳、轮次、采样点数、输出状态和告警。")
        self.tabs.addTab(self.monitor, "运行监控")
        self.note = text_label("仪器由原 Python 进程持有。实验期间请保持进程运行。", "muted")
        layout.addWidget(self.note)
        bar = W.QHBoxLayout()
        self.grant = button("预览授权", self.preview, "grant")
        self.copy = button("复制接入路径", self.copy_file)
        self.stop = button("停止并收回控制权", self.request_stop, "stop")
        bar.addWidget(self.grant)
        bar.addWidget(self.copy)
        bar.addStretch()
        bar.addWidget(self.stop)
        layout.addLayout(bar)
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.poll)
        self.timer.setInterval(500)
        self.busy(True)

    def busy(self, pending):
        self.pending = pending
        editable = not (self.live or pending)
        for i in (0, 1):
            self.tabs.widget(i).setEnabled(editable)
            self.tabs.setTabEnabled(i, not self.live)
        self.grant.setEnabled(editable and not self.fault)
        self.copy.setEnabled(self.live and bool(self.file) and not self.closing)
        self.stop.setEnabled(self.live and not self.closing)

    def load(self, data):
        self.project.setText("Agent 授权   /   " + Path(data["project"]).name)
        self.project.setToolTip(data["project"])
        self.devices.clear()
        while self.stack.count() > 1:
            widget = self.stack.widget(1)
            self.stack.removeWidget(widget)
            widget.deleteLater()
        self.forms.clear()
        for info in data["devices"]:
            detail = info["model"]
            if info.get("channel") is not None:
                detail += f"   CH {info['channel']}"
            item = W.QListWidgetItem(info["name"] + "\n" + detail)
            if info["kind"] == "unsupported":
                item.setFlags(C.Qt.ItemFlag.NoItemFlags)
                item.setText(item.text() + "  ·  不支持")
            else:
                item.setCheckState(C.Qt.CheckState.Unchecked)
            self.devices.addItem(item)
            form = InstrumentForm(info)
            self.forms.append(form)
            self.stack.addWidget(scroll(form))
        if self.forms:
            self.devices.setCurrentRow(0)
        if not self.inputs:
            self.quota_form.addRow(text_label("以下限制分别应用于每台勾选的仪器。心跳由外部 Agent 运行程序独立发送。"))
            for key, title in QUOTAS.items():
                edit = self.inputs[key] = W.QLineEdit()
                self.quota_form.addRow(title, edit)
        for key, edit in self.inputs.items():
            edit.setText(str(data["defaults"][key]))
        self.tabs.setCurrentIndex(0)
        self.state.setText(f"待授权   ·   {len(self.forms)} 个设备条目")

    def refresh_devices(self):
        self.busy(True)
        self.send("refresh")

    def preview(self):
        try:
            common = {k: number(edit, QUOTAS[k], k in ("max_points", "max_rounds", "max_remeasures"))
                      for k, edit in self.inputs.items()}
            selection = {}
            for i, form in enumerate(self.forms):
                if self.devices.item(i).checkState() == C.Qt.CheckState.Checked:
                    try:
                        selection[form.row["name"]] = common | form.limits()
                    except ValueError:
                        self.tabs.setCurrentIndex(0)
                        self.devices.setCurrentRow(i)
                        raise
            if not selection:
                raise ValueError("请勾选至少一台可用仪器")
        except ValueError as exc:
            W.QMessageBox.warning(self, "请检查参数", str(exc))
            return
        self.busy(True)
        self.send("preview", selection)

    def confirm(self, review):
        dialog = W.QDialog(self)
        dialog.setWindowTitle("确认实验授权")
        dialog.resize(720, 620)
        layout = W.QVBoxLayout(dialog)
        members = review.get("instruments") or {review["instrument"]: review}
        layout.addWidget(text_label("核对以下仪器、范围、单位和验收记录", "heading"))
        layout.addWidget(text_label(next(iter(members.values()))["project"]))
        lines = []
        for name, config in members.items():
            lines.append(f"{name}  ·  {config['model']}  " + "  ".join(config["addresses"]))
            for mode, spec in config["modes"].items():
                lines.append(f"  {mode}   [{spec['lower']}, {spec['upper']}] {spec['unit']} "
                             f"{spec.get('amplitude', '')}   步长 ≤ {spec['max_step']}")
            if not config["modes"]:
                lines.append("  仅读取")
        raw = W.QPlainTextEdit()
        raw.setReadOnly(True)
        raw.setPlainText("\n".join(lines) + "\n\n完整授权参数\n" +
                         json.dumps(review, ensure_ascii=False, indent=2))
        layout.addWidget(raw)
        layout.addWidget(text_label("确认后将独占所选仪器，开始失联计时。整组任一设备异常都会触发收回。"))
        buttons = W.QHBoxLayout()
        buttons.addWidget(button("返回修改", dialog.reject))
        buttons.addStretch()
        buttons.addWidget(button("确认并启动授权", dialog.accept, "grant"))
        layout.addLayout(buttons)
        if dialog.exec():
            self.state.setText("核验仪器中…")
            self.send("authorize", review)
        else:
            self.busy(False)

    def copy_file(self):
        if self.live and self.file:
            W.QApplication.clipboard().setText(self.file)
            self.note.setText("已复制会话文件路径。仅交给同机的指定 Agent，请勿发送文件内容。")

    def poll(self):
        if self.live and not self.polling:
            self.polling = True
            self.send("status")

    def request_stop(self):
        self.send("stop")
        self.stop.setEnabled(False)
        self.copy.setEnabled(False)
        self.state.setText("正在收回…")

    def update_status(self, data):
        lines = []
        alerts = list(data["alerts"])
        beats = []
        for name, item in data["instruments"].items():
            output = item["output"]
            lines.append(f"{name}    ·    {OUTPUT.get(output, output)}")
            if item["run"]:
                lines.append(f"轮次 {item['run']}   ·   {item['points']} 点")
            beats.append(item["heartbeat_age_s"])
            alerts.extend(f"{name}  {s}" for s in item["alerts"])
            if data["closed"] and output not in ("off", "read_only", "logical_off"):
                alerts.append(f"{name} 输出关断未核实")
        if data["reason"]:
            lines.append("\n结束原因  " + data["reason"])
        lines.extend(alerts)
        self.monitor.setPlainText("\n".join(lines))
        if data["closed"]:
            self.timer.stop()
            self.live = self.closing = False
            self.file = None
            self.fault = bool(alerts)
            self.busy(False)
            self.state.setText("需人工核查" if alerts else "已收回")
            self.note.setText("有告警，请人工核查输出并重新打开面板。" if alerts else
                              "会话已结束。下一次实验需要重新预览和确认。")
        elif data["reason"] or self.closing:
            self.state.setText("正在核验停机…")
            self.copy.setEnabled(False)
        elif None in beats:
            self.state.setText("已授权 · 等待首次心跳")
        else:
            self.state.setText(f"最近心跳   {max(beats):.1f} 秒前")

    def receive(self, message):
        action = message["action"]
        if action == "status":
            self.polling = False
        if "error" in message:
            self.busy(False)
            if not self.live:
                self.state.setText("未授权")
            W.QMessageBox.warning(self, "操作失败", message["error"])
            return
        value = message["value"]
        if action == "refresh":
            self.busy(False)
            self.load(value)
            self.send("loaded")
        elif action == "preview":
            self.confirm(value)
        elif action == "authorize":
            self.live = True
            self.file = value
            self.tabs.setCurrentIndex(2)
            self.monitor.clear()
            self.busy(False)
            self.state.setText("已授权 · 等待首次心跳")
            self.note.setText("请复制路径交给同机 Agent。面板不代发心跳。")
            self.timer.start()
            self.poll()
        elif action == "status":
            close_after_stop = self.closing
            self.update_status(value)
            if close_after_stop and not self.live and not self.fault:
                self.close()

    def closeEvent(self, event):
        if self.pending or self.closing:
            event.ignore()
        elif self.live:
            event.ignore()
            answer = W.QMessageBox.question(
                self, "会话仍在运行", "停止并收回整组仪器，核验停机结果后关闭窗口？",
                W.QMessageBox.StandardButton.Yes | W.QMessageBox.StandardButton.No,
                W.QMessageBox.StandardButton.No)
            if answer == W.QMessageBox.StandardButton.Yes and self.live:
                self.closing = True
                self.request_stop()
        else:
            event.accept()


class Link(C.QObject):
    received = C.pyqtSignal(dict)
    disconnected = C.pyqtSignal()

    def send(self, action, data=None):
        try:
            print(json.dumps(dict(action=action, data=data), allow_nan=False), flush=True)
        except BrokenPipeError:
            self.disconnected.emit()

    def read(self):
        # Do not block the GUI loop or hold a buffered stdin lock on interpreter exit.
        buf = b""
        try:
            while chunk := os.read(0, 65536):
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    self.received.emit(json.loads(line))
        finally:
            self.disconnected.emit()


def main():
    app = W.QApplication(sys.argv)
    link = Link()
    window = Window(link.send)

    def disconnected():
        window.timer.stop()
        if window.live:
            W.QMessageBox.critical(window, "控制端已断开", "无法确认仪器状态，请立即人工核查。")
        app.exit(1)

    link.received.connect(window.receive)
    link.disconnected.connect(disconnected)
    window.show()
    Thread(target=link.read, daemon=True).start()
    link.send("ready")
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
