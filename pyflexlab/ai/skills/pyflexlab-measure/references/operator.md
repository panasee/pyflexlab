# Agent 的单台与多仪器接管

人工在原 Notebook 或脚本中选择已经初始化的空闲仪器，预览限制后明确交接。Agent 在同一台电脑上用命令行或 Python 自由编排操作。循环、判断、采样时间和跨仪器分析由 Agent 决定。常规单源扫描可选 Recipe。原有人工流程无需启动服务，也无需改写 Recipe。

仪器代码按型号和模式在开发阶段验收。日常实验和更换电脑均无需提交验收记录，每次实验仍需人工确认安全边界。示例数值只用于模拟，请勿复制到真机。

## 授权边界与方法选择

同一次授权内，Agent 可自行组合标准 Recipe、单次仪器操作、自编 Python、仪器内置程序、其他驱动及 PyVISA 通信。选择方法无需逐项申请。授权仪器、通道、读写范围、保护值、步长与脉冲权限、时间限制、配额和文件规则始终有效。只读设备仍只读。

| 执行路径 | 谁负责检查和记录 |
| --- | --- |
| 经过 Host 的操作，例如 `client.direct` 或内置 I–V 扫描 | Host 校验请求、协调访问、记录操作，故障或失联时尝试整组停机。 |
| 自己打开的 PyVISA 连接、驱动、仪器内置程序 | Agent 自查每一步和异常路径，记录原始数据、时序、配额消耗和关断回读。Host 无法强制检查外部命令、保证独占、自动计数或确保仪器程序停止。 |
| 混合 Recipe | 分别按每个操作实际经过的路径判断。Notebook 可保存代码和显示结果，无法自动捕获全部独立通信。 |

独立通信前核对授权地址和共享通道。面板显示 Host 缓存，不能证明独立程序已停止。仪器内部高速测试应事先确定设备端保护、有限执行范围、中止方式和结束回读。用户停止、失联、保护触发或输出不明时需要停止整组，另外核实独立运行的程序和实际输出。

独立 Kernel 已提供 `proj_path`。自定义 CSV 可在 `proj_path / "AI"` 内用新文件名独占创建。使用完整 Recipe 时可通过 `from pyflexlab.ai import AgentFlow` 创建 `flow = AgentFlow(client)`，调用 `flow.run_recipe(recipe)`。默认数据目录在项目的 `AI/recipes` 下，独立于人工记录，不改项目索引。需要复用 Host 的仪器对象时，通过 `RecordSource` 调用 `client`。详见[独立通信和自定义记录示例](interactive.md#independent-instrument-access)。

## 像 Notebook 一样分步实验

保留同一个外部运行程序或 MCP 连接。人工继续在自己的 Notebook 中初始化和授权仪器。Agent 使用独立的 Python Kernel，单元格之间保留变量、函数和导入的库。后台采样在外部运行程序里进行，分析、绘图和等待用户反馈期间都能继续。原有 CLI 和 `Client` 可以独立使用。

### 首次在实验电脑上配置

人工在每台电脑上激活已安装 PyFlexLab 和配套 PyOmnix 的 Conda 环境。无需项目源码或旧对话。根据使用范围选择一条命令。

| 作用范围 | 命令 | Skill 目录 | MCP 配置 |
| --- | --- | --- | --- |
| 当前用户的所有项目 | `pyflexlab-ai setup --global` | `~/.codex/skills/pyflexlab-measure` | `~/.codex/config.toml` |
| 当前工作目录 | `pyflexlab-ai setup --local` | `./.agents/skills/pyflexlab-measure` | `./.codex/config.toml` |

全局模式下，若设置了 `CODEX_HOME`，表中的 `~/.codex` 改为该目录。无需在 Codex 打开家目录。局部模式下，先进入打算在 Codex 中打开的目录。省略范围参数等同于 `--local`，也可用 `python -m pyflexlab_ai setup --project .` 明确指定已有工作目录。一般只需选择一个范围，避免同名 Skill 重复出现或项目 MCP 覆盖全局设置。

默认创建指向已安装库内 Skill 目录的符号链接。同一安装位置的文档随包更新。不要直接编辑链接中的文件，这会改动库内原件。创建链接失败时会报错。如需改为复制，显式执行 `pyflexlab-ai setup --global --copy-skill` 或 `pyflexlab-ai setup --local --copy-skill`。复制模式下，每次升级后都要带上 `--copy-skill` 重跑命令。已有链接和目录不会互相覆盖。

首次配置会在用户目录下创建专用虚拟环境，读取 Conda 内已有的库，仅在专用环境中补装可选 MCP 依赖。默认提供本机 Python Kernel，添加 `--structured-only` 可关闭任意 Python 单元格工具。重跑命令会保留已启用的仅结构化模式。

程序先检查未授权访问会被拒绝，再用临时 SimMeter 验证交接、单点测量、Notebook 归档和关断。成功时报告应包含 `ok=true`、`simulator=SimMeter`、`reading_A=0.001` 和 `output=off`。测试项目会自动清理。自检不会枚举真机，不会替外部运行程序维持实验心跳。

报告里的 `scope` 表明生效范围，`skill_mode` 为 `link` 或 `copy`，`skill` 和 `config` 指向实际部署位置。专用环境中的 `local_settings` 文件保存解释器、MCP 启动参数和文档校验值，不写实验凭据。请保留该 Conda 环境。

遇到同名手工配置或修改过的 Skill，程序会停止。请比较已有条目并先备份人工改动。若误用了旧版安装包，检查当前环境中的 `python -m pyflexlab_ai --help` 是否列出 `setup`。若 PyOmnix 接口缺失，请先核对控制环境中的配套版本，见[分析要求](#ai-数据检查与绘图)。

核对配置后，在 Codex 启动新会话。局部模式需打开并信任报告中的 `project`，全局模式可打开任意实验工作目录。可发送以下消息。

> 使用 pyflexlab-measure，阅读操作指南，检查 pyflexlab MCP 能否列出工具。尚未授权，不得接入仪器。告诉我你将怎样保持心跳、核实测量边界，以及如何停止和交还控制权。

本机模拟自检不能证明 Codex 已加载项目配置，也不能证明真机当前状态符合交接要求。找不到 Skill 时检查工作目录和入口；找不到 MCP 时核对当前解释器、项目受信任状态和服务启动日志。不要用原始驱动绕过授权。首次练习见[先运行模拟](#先运行模拟)，真机开放前见[实机开放与局限](#实机开放与局限)。

### 多台电脑与文件保护

多台电脑可以通过 OneDrive 共用实验数据。建议各自在本机执行 `setup --global`，也可以在同步目录外各自选择工作目录执行 `setup --local`。不要同步本机配置、符号链接或授权文件。切换样品只需重新交接。

旧共享部署命令和带共享版本参数的启动方式已停用。新命令不会自动选择、更新或清理数据库下的 `codex` 目录。若原工作区内仍有旧项目配置，它可能覆盖用户级 MCP，请改用没有旧配置的工作目录。遇到冲突先由人工核对，不要自行删除。

人工创建 Host 时传入 `project=flow.proj_path`。Agent Kernel 同时保护授权项目和人工端配置的整个输出数据库，包括其他样品、根目录文件和 AI 目录。未配置数据库时仍保护授权项目。读取和创建新文件可直接执行。修改、追加、删除、重命名或替换已有文件，先在对话中列出操作、路径、变更内容和覆盖风险并等待人工明确同意。批量操作逐项列明。详见[文件确认](interactive.md#file-changes)。整项目移除和项目索引管理保留给人工。自动保存本次采集、报告和实验 Notebook 仍由程序正常完成。

确认由 Agent 根据聊天回复传达，库无法独立核验聊天内容。独立 Kernel 的 Python 审计钩子会拦截常见文件操作。外部终端、编辑器、原生库、子进程及同步客户端由操作规程约束，未修改 Windows 文件权限。人工 Notebook 不安装该钩子。

### 仪器授权面板

此窗口仅供人工使用。先在安装了 PyQt6 的桌面 Python 环境中创建 `MeasureFlow`，照常加载和初始化仪器，确保选中的仪器空闲且输出状态符合交接要求。在原 Notebook 中执行下列代码可查看已加载的仪器并授权真机或模拟表。

```python
panel = flow.launch_agent_gui()
```

1. 核对项目、地址、通道和仪器名称。面板读取 `flow.instrs`，同一对象的别名只显示一次，列表名称按 1 开始编号，例如 `tests_1`。新增设备后点“刷新已加载仪器”，会重置表单。重新调用会返回同一个面板。故障设备请勿勾选。
2. 勾选仪器并分别配置。仅当源表有明确依据不支持保护查询时，人工可额外传入 `unsupported={(型号, 模式): 依据}` 并逐模式勾选特别授权。检查单位、保护值和保持时间。6221 交流填峰值，锁相正弦输出填有效值。锁相逻辑关闭仍有残余输出。
3. 核对“运行保护”。轮数、点数、补测次数、计划等待上限和无进展超时沿用当前进程设置。点“预览授权”检查完整范围。只有在“确认并启动授权”后才会核验仪器状态并交接。仅把“复制接入路径”得到的路径交给同机 Agent。面板不会代发心跳，失联计时从授权开始。
4. “运行监控”显示缓存的状态、当前轮次和心跳。点“停止并收回控制权”停止整组，或在原进程执行 `panel.reclaim()`。关窗时确认后会等待停机核验，有告警或输出不明时保留窗口，请人工检查并用 `panel.status()` 核对。再次实验需要重新授权。

窗口使用独立的 Qt 进程，仪器和 Host 始终留在原进程。保持原 Python 进程及 Notebook Kernel 运行。不要通过重启 Kernel 或强制结束进程停机。驱动阻塞、原进程崩溃或中断可能延迟或阻止软件停机，必要时使用硬件保护。远程 Notebook 的窗口出现在 Kernel 所在电脑的桌面。

面板只定义安全边界和允许的操作。实验参数由 Agent 根据目标自主决定或与用户讨论后确定。6221 面板只选 AC/DC。AC 支持正弦、方波和斜坡波。交接时会检查当前波形，运行时可用波形见 `limits.waveforms`。旧脚本显式传入的 6221 交流波形记录仍限定该列表。

“允许脉冲”默认不勾选，按仪器和加源模式分别授权。勾选只授予权限，普通加源、扫描和关闭输出仍按原最大步长执行。做脉冲时，Agent 在需要直接跳变的每个边沿单独标记 `pulse=True`。例如使用 `device.uni_output(value, type_str="volt", pulse=True)`，或在 `sample_at` 中带同一标记。标记只对当前操作有效。

每次跳变仍受输出范围、保护、最短间隔、保持时限和 SR860 总峰值及直流偏置步长约束。跨调用维持电平需要授权 `call_hold_s`。返回基线的直接跳变也要显式标记。该功能不自动产生定宽脉冲，不保证硬件时序。

授权后直接在现有的加源操作中按需传入参数。未传入的参数沿用仪器当前值。

- 锁相内部参考和 6221 交流可传 `frequency`（Hz）。锁相开始后台采集时也可指定频率，带源采样行记录 `frequency_Hz`。外部参考不自动切换为内部参考。
- SR860 面板填写仪器设定总峰值上限和偏置最大步长。按 `|offset| + √2 × RMS` 检查每一步，总峰值上限不超过 6 V，直流偏置绝对值不超过 5 V。请按实际接线和负载折算样品安全值，高阻差分下可能达到设定值的两倍。见 [SR860 手册](https://www.thinksrs.com/downloads/pdfs/manuals/SR860m.pdf#page=98)。动态模式交接要求偏置为零。Agent 在加源或启动采集时可传 `offset`（V），采样记录 `offset_V`。关断先降交流至仪器下限，再按步长回零直流并回读。
- 6221 交流可传 `waveform`（`sine`、`square`、`ramp`），方波或斜坡可传 `duty`（百分比）。切换时波形可能重新加载，请考虑稳定时间。仍须明确幅值和单位。Python 显式限定的波形或频率继续生效。

### 每次人工交接

人工在原进程用 `session = host.authorize(review)` 交接后，仅将 `str(session.file)` 的绝对路径交给 Agent。Agent 用它作为 `connect_session` 的 `session_file` 参数，接着调用 `capabilities` 核对仪器、权限和心跳周期。每份授权只需接入一次。结束前导出 Notebook，调用 `end_session` 并由控制端核验停机状态。下一次授权再显式接入，不能顶替正在使用的授权。不要将授权路径、令牌写进持久配置。其他支持 stdio 的客户端可用下面的配置，将 Python 替换成专用解释器的绝对路径。

```json
{
  "mcpServers": {
    "pyflexlab": {
      "command": "python",
      "args": ["-m", "pyflexlab_ai.mcp", "--on-demand"]
    }
  }
}
```

| 启动参数 | 行为 |
|---|---|
| 默认 | Agent 可调用 `start_kernel`、`execute_cell`、`interrupt_kernel` 和 `close_kernel`。第一次启动前不创建 Kernel。 |
| `--on-demand` | 仅按本次显式交接连接。忽略环境中已有的 `PYFLEXLAB_AI_SESSION`，不能与 `--session` 或 `--start-kernel` 同用。 |
| `--start-kernel` | 人工预先启动独立 Kernel，后续再次启动保留同一命名空间。 |
| `--structured-only` | 仅注册结构化工具，保留直接操作、后台采集、Recipe、分析与归档。 |
| `--session PATH` | 显式指定本次会话文件，也可通过环境变量传入。 |

**仅向可信的本机 Agent 开放 Python 执行。** Kernel 使用当前系统用户的权限，可以访问本机文件和导入其他库。库级验权只约束经授权客户端提交的操作，独立进程不提供系统级沙箱。请勿让 Agent 接入人工的 Notebook 内核。使用结构化模式可以关闭本服务的任意 Python 执行入口。

外部运行程序必须独立定时调用 `heartbeat`，包括用户停下来检查结果和执行长单元格期间。默认每 60 秒一次，连续 180 秒失联整组停止。MCP 连接本身、后台采集和 Kernel 均不代发。运行程序没有定时调度能力时，先解决心跳再加源。详见下方运行程序示例。

### Python 分步调用

模拟示例假设人工已给 `smu` 授权 1 V、测电流、至少 60 点和足够的 `call_hold_s`，且已启动外部心跳。以下代码块分别执行。Agent 也可以通过相应名称的 MCP 工具完成同样的步骤。

```py
import os
from pyflexlab_ai.experiment import Experiment

lab = Experiment(os.environ["PYFLEXLAB_AI_SESSION"])
print(lab.start_kernel())
print(lab.execute_cell("import numpy as np"))
run = lab.start_capture("smu", "curr", 60, 1.0, mode="volt", value=1.0)
job = lab.capture(run)
print(lab.execute_cell(f"run = {run!r}"))
```

任意时刻执行下一格。用游标查看新数据，或在独立 Kernel 中用已经注入的 `client` 按运行编号读取。保存下来的变量可在下一格复用。

```py
view = job.snapshot()
print(view["state"], view["cursor"], view["samples"][-3:])
print(lab.execute_cell("""
rows = client.result(run).data
i = np.array([r["sense"] for r in rows])
print(len(i), i.mean() if len(i) else "等待首个采样点")
"""))
```

```py
print(job.snapshot(offset=view["cursor"]))
print(lab.execute_cell("print(i[-3:])"))
# 需要提前正常结束时调用 job.cancel()，紧急停机用 lab.client.stop(run)。
finished = job.wait()
print(finished["state"], finished["error"], finished["final"])
print(lab.notebook.path)
lab.close()
```

- `job.snapshot()` 的游标按采样尝试计数，包括明确缺失的点。MCP 对应 `capture_data`，使用上次返回的 `cursor` 作为下一次 `offset`。查看 `state`、`error` 和 `final` 核实结束情况。实际时间以记录的 `timestamp` 为准，60 个间隔 1 秒的点首末相隔约 59 秒。
- 只读仪器可省略 `mode`、`value`。单点偏置使用 `sample-at`。连续偏置需要人工授权的 `call_hold_s` 长于采样间隔并留足通信余量。结束时请求本轮源关断。锁相等设备须区分逻辑关闭和物理零输出。不同仪器可以各开一个任务，同一轮内的偏置调整按下文记录。
- `cancel_capture` 等当前仪器调用返回后收尾。紧急停止应立即用 `stop` 撤销整组授权。中断单元格仅中断 Python。关闭 Kernel 丢弃其中的变量，外部任务继续运行。关闭 `Experiment` 时会请求结束它启动的后台采样。用完授权后明确调用 `end_session` 或由人工收回，检查归档。普通 Python 异常保留已执行部分，重试前先核对仪器状态。
- 新的交互运行程序在 `项目/AI/interactive/<编号>.ipynb` 自动保存代码、标准输出、图、错误和操作记录。MCP 的 `export_notebook` 返回当前路径。文本中的本次会话文件名和令牌会被过滤。不要在程序中展示密钥或将其写入图片、编码文本等内容。分享前人工检查。记录不包含可重建授权的初始化代码，重新测量需另行授权，避免直接运行全部单元格。
- 每个新动作都用新请求编号。同一运行程序内，后台采集可用相同编号和完全相同的参数查询已提交的任务。连接丢失后检查原始记录，不要重放加源单元格。

后台采集建立原始 CSV 后，从 `capture_data`、`status` 或 `result` 的 `data_file` 读取完整路径。`archive` 是本轮分配的目录。尚未创建 CSV 时 `data_file` 为空。多台表各取自己的运行编号，无需搜索数据目录。

详细的工具选择、分步判断和取数画图示例见 [Agent 交互指南](interactive.md)。

### 采集中途调整和条件结束

`start_capture` 允许在已授权范围内改变同一轮的输出目标。直接用 Python 的 `client.call("ramp", ...)`、CLI 的 `direct ramp` 或 MCP 的 `source`，传入后台任务的运行编号。采样、调节和回读在同一台仪器上串行执行。心跳、紧急停止和其他仪器保留独立控制。改变源模式需先结束本轮。

| 参数 | 规则 |
|---|---|
| `interval_s` | 必填，采样间隔为正数。爬升、仪表通信可能使间隔变长，以实际时间戳为准。 |
| `count` | 采样尝试上限，包括额外主动读数和缺失点。指定时长或条件时可省略，使用该仪器获批的 `max_points`。 |
| `duration_s` | 初始加源完成后、即将开始采样时起算。仅设时长时到时结束，进行中的仪器调用会先收尾。同时设置 `until` 时，这是最早可触发的时间。 |
| `until` | `kind` 为 `above`、`below` 或 `stable`，`window` 为连续点数，`value` 是读数单位下的阈值或容差。锁相读数还需 `component`，从 `X`、`Y`、`R`、`theta` 中选择。 |

以上三项结束参数至少提供一项。上限触发要求窗口内每点均 ≥ 阈值，下限触发要求每点均 ≤ 阈值。稳定判断要求最近 N 点的总体标准差 ≤ 容差，采用 `ddof=0`，N 至少为 2。时长下限内的点也会进入窗口，到达下限之后按新读数判断。主动改变偏置保留窗口，缺失点会清空窗口。触发窗口跨过不同偏置时，应分别分析各段，不能据此断定最后一个偏置已经稳定。

以下为模拟表的独立示例。假设在同一授权下已创建 `lab`，已确认 `smu` 可以输出 1 V 和 0.5 V，且允许保持超过 1 秒。外部心跳继续运行。每段代码可分开执行。

```py
from uuid import uuid4

run = lab.start_capture("smu", "curr", interval_s=1, count=60,
                        mode="volt", value=1, duration_s=10,
                        until={"kind": "below", "value": 0.0006, "window": 3})
job = lab.capture(run)
print(job.snapshot())
```

确认已有读数且任务仍在运行后，根据实验目的决定是否调压。只观察恒压时请保持目标不变。

```py
reply = lab.client.call("ramp", dict(id=run, mode="volt", value=0.5),
                        request_id=uuid4().hex)
if not reply.ok:
    raise RuntimeError(reply)
print(job.snapshot()["changes"])
```

```py
outcome = job.wait()
print(outcome["state"], outcome["stop_reason"], outcome["goal_met"])
print(outcome["trigger"], outcome["changes"], outcome["final"])
```

- `job.snapshot()` 和 MCP `capture_data` 直接返回 `conditions_changed`、`changes`、`trigger`、`stop_reason`、`goal_met` 等字段。控制端 `status`、`result` 和 `metadata.json` 把相同信息放在 `capture` 中。每次不同目标确认生效后，记录前后值、时间、回读来源和已完成的点数 `after_point`。两次采样之间往返调节也会分别留下记录。读取快照不会增加采样点，主动执行 `sense` 或 `sample-at` 会计入采样和条件窗口。
- 采样尝试中的 `condition_index` 从 0 开始，每次目标改变递增。它描述指令目标变化。实际输出需另外核对 `actual`、`setpoint` 和 `readback`。未提供实际回读时不可断言样品端电压恒定。
- 当时长或条件尚未满足而先耗尽点数时，结果为 `incomplete`、`stop_reason="count"`、`goal_met=False`。发生缺失后仍可能触发成功，但数据状态仍为 `incomplete`。用 `trigger` 复查判定窗口的起止点及统计值，用 `final` 检查输出。
- 详细说明见 [仪器与组合](instruments.md) 和 [采集与数据分析](capture.md)。

## 多仪器自由组合

下面用模拟表和温控器说明两个进程的分工。人工在控制端准备仪器，给每个逻辑通道取唯一名字，组合后核对一次完整预览。所有成员属于同一项目，心跳间隔一致，各自独立计轮、计点和执行保持超时。

```py
from pathlib import Path
from tempfile import mkdtemp
from pyflexlab.ai import GroupHost, Host
from pyflexlab.equip_wrapper.simulated import SimITC, SimMeter

root = Path(mkdtemp())
meter = SimMeter()
meter.setup(source_type="volt")
meter.set_sense_model(lambda: meter.get_output_status()[0] / 1000)
group = GroupHost(
    Host(project=root, instrument=meter, instrument_id="drain"),
    Host(project=root, instrument=SimITC(instant=True), instrument_id="bath"),
)
review = group.preview({
    "drain": dict(modes={"volt": dict(lower=0, upper=1, compliance=0.002,
                                      max_step=0.05)}, max_wait_s=1),
    "bath": dict(modes={}),
})
print(review)
```

人工确认后执行 `session = group.authorize(review)`。仅将 `session.file` 的路径交给外部运行程序。下例假定它已经按下文设置环境变量和独立心跳，组心跳周期取 `client.capabilities().heartbeat_s`。

```py
import os
from pyflexlab_ai import Client

client = Client.connect(os.environ["PYFLEXLAB_AI_SESSION"])
print(client.capabilities().instruments)
with client.direct("drain") as drain, client.direct("bath") as bath:
    for v in (0.1, 0.2, 0.3):
        temperature = bath.read("temperature")
        if temperature.reading > 301:
            break
        point = drain.sample_at(v, type_str="volt", wait_s=0.1)
        if "missing_id" in point:
            break
        print(temperature.sample, point.sample)
        if abs(point.reading) > 0.00015:
            break
print(client.result(drain.id))
client.end_session()
```

- `capabilities` 列出各成员的 `reads`、`sources`、`recipe`、`limits`、剩余轮数和当前运行编号。`read(quantity)` 返回带时间戳的样本或明确的缺失点号。`sense(quantity)` 只返回读数或已知缺失对应的 `None`。
- `sample_at` 在一次调用内爬升、等待并采样，受 `max_wait_s` 约束。未授权 `call_hold_s` 时返回前回零并关闭。有保持授权时可以分别调用 `ramp_output`、`uni_output`、`read`、`get_output_status` 和 `output_switch("off")`。外部等待不刷新保持期限。跨设备调用各有时间戳，不保证硬件同步。
- CLI 按名称开始，例如 `pyflexlab-ai direct begin drain --request-id a`，然后用返回的编号执行 `pyflexlab-ai direct sample-at RUN volt 0.1 --wait-s 0.1 --request-id b`。请求号在全组唯一。原单源接口在组内使用 `client.start(plan, instrument="drain", request_id=...)` 或 CLI 的 `--instrument drain`。
- `项目/AI/组号/group.json` 关联每台仪器的子目录。按仪器保存命令、读数和时间，锁相的多分量及单位在 CSV 中为 JSON。只加源时查看 `commands`，不要把设定值当成测量。各成员的记录时间为主机取样完成时刻。
- 运行异常、失联、`stop`、`session.reclaim()` 或 `end-session` 撤销整组并通知所有成员独立停机。只读成员不发送控制命令。等待 `session.closed` 并逐项检查 `session.status()["instruments"]` 中的输出和告警。重新执行需整组重新授权。参数被拒绝且尚未操作仪器时可以修正。

## 仪器能力与授权边界

每个 Host 只接收已配置的对象。新增设备的 `modes` 为空字典时只允许读，授权加源时只列一个预配置模式。每个源必须提供 `lower`、`upper`、`max_step`。交接前核对实际设备、通道、接线和允许的操作。

| 型号 | 模式与读数 | 加源、保护与退出 |
| --- | --- | --- |
| SimMeter、6430、2400、2450 | `volt` 或 `curr`，测互补量 | 直接操作或单源 Recipe，沿用下文授权规则 |
| B2902B | 按通道分别建 Host，`volt` 或 `curr` | 预先固定模式和源量程，关闭自动开关输出，核对 `compliance` 和互补量跳闸回读。回零，关闭并查询对应通道 |
| 6221 | `dc`、`sine`、`square`、`ramp`，只加源 | 面板仅选 DC 或 AC。交流授权对应 `waveform="ac"`，仅可使用 `limits.waveforms` 所列波形。固定量程和电压保护 `compliance`，检查过温与限压位。交流需零偏置、固定波形量程、内部启动。退出降幅、终止波形并核验输出已关。DC 回零关断。未开放 6221 硬件脉冲序列、Delta 和任意波 |
| SR830、SR860 | `read` 或 `sine`，读取 `lockin` 的 X、Y、R、theta。提供顶层 `input_unit` 为 V 或 A，SR860 的 DAT1–4 必须依次对应这四项 | 正弦 `volt` 默认不锁定频率。仅在 Python 授权中显式提供 `frequency`（Hz）时核验固定频率。SR860 面板授权 `max_peak`、`max_offset_step`，由 Agent 调节 `offset`。旧 Python 授权显式指定的 `offset` 仍固定。两种型号均需明确 `allow_no_compliance=True` 和 `allow_residual=True`。逻辑关断后核验交流下限，动态偏置回零，固定偏置保持原值 |
| 2182、SR830Aux、SR860Aux | `read`，读取 `volt` | 只读，AUX 仅输入。共享物理驱动的通道串行通信 |
| Lakeshore、MercuryITC、ITC503、SimITC | `read`，读取 `temperature`，K | 只读样品温度 |
| IPS、SimMag、RotatorProbe | `read`，分别读取 `field`（T）和 `angle`（度） | 只读。转台单次查询脉冲，不重连、不发运动或急停命令，越界通知人工 |

激光不在本轮范围内。Wrapper6500 的构造器明确未实现，无法交接。

### 交流幅值

交流指令必须显式声明口径，缺失或不符时执行前拒绝。按仪器设定值授权，不能据此推断样品端实际信号。

- [6221 手册 7-29](https://download.tek.com/manual/622x-901-01%28B-Jun2005%29%28Ref%29.pdf#page=233) 的 `SOUR:WAVE:AMPL` 使用峰值。用 `amplitude="peak"` 或 `--amplitude peak`，上下界和步长均为 A 峰值。回报 `peak_A`、`peak_to_peak_A` 和理想零偏置波形的 `rms_A`。峰峰值为峰值两倍。正弦、双极方波和线性斜坡的总 RMS 分别为峰值除以 √2、1、√3。非对称方波可能有非零均值。保护位见[状态寄存器 11-15](https://download.tek.com/manual/622x-901-01%28B-Jun2005%29%28Ref%29.pdf#page=317)。
- [SR830 手册](https://www.thinksrs.com/downloads/PDFs/Manuals/SR830m.pdf#page=7) 和 [SR860 手册](https://www.thinksrs.com/downloads/pdfs/manuals/SR860m.pdf#page=80) 的 `SLVL` 使用 Vrms。用 `amplitude="rms"` 或 `--amplitude rms`。SR830 以高阻负载标称，SR860 以两个 50 Ω 负载间的差分电压标称，须先核实实际接线。SR830 使用 2 mV 网格，SR860 使用三位有效数字。

## 先运行模拟

安装当前版本后，在一个持续运行的 Python 进程中执行以下代码。示例创建独立的临时项目。实际交接使用 `project=flow.proj_path`，传入人工配置好的对象。

```python
from pathlib import Path
from tempfile import mkdtemp
from pyflexlab.ai import Host
from pyflexlab.equip_wrapper.simulated import SimMeter

project = Path(mkdtemp())
smu = SimMeter()
smu.setup(source_type="volt")
smu.set_sense_model(lambda: smu.get_output_status()[0] / 1000)
host = Host(project=project, instrument=smu, instrument_id="smu")
review = host.preview(dict(modes={
    "volt": dict(lower=-1, upper=1, compliance=0.002, call_hold_s=30)
}))
print(review)
```

确认仪器空闲并核对实际生效的限制，之后再单独执行下一段。授权时检查输出已关闭、设定值为零、源和测量模式相配、量程覆盖扫描范围。拒绝交接时不会替你重新配置。每份预览只能确认一次。

```python
session = host.authorize(review)
print(session.file)  # 只把路径交给同机指定的运行程序
```

在外部进程将 `PYFLEXLAB_AI_SESSION` 设为上述路径。以下 Python 代码展示一次完整的模拟任务。定时发送心跳的是这个运行程序，CLI、客户端与控制进程均不代发。长时间任务要在心跳失败时停止规划并通知人工。

```python
import os
from threading import Event, Thread
from time import sleep
from uuid import uuid4
from pyflexlab_ai import Client

client = Client.connect(os.environ["PYFLEXLAB_AI_SESSION"])
grant = client.capabilities()
assert grant.ok and grant.limits["model"] == "SimMeter"
done = Event()

def heartbeat():
    while not done.is_set():
        if not client.heartbeat().ok:
            return
        done.wait(grant.limits["heartbeat_s"])

thread = Thread(target=heartbeat, daemon=True)
thread.start()
try:
    plan = dict(mode="volt", unit="V", points=[0, 0.04, 0.02, 0])
    check = client.preflight(plan)
    if not check.ok:
        raise ValueError(check)
    run = client.start(plan, request_id=uuid4().hex)
    if not run.ok:
        raise ValueError(run)
    while client.status(run.id).state == "running":
        sleep(0.1)
    print(client.result(run.id))
    report = client.analysis(run.id)
    if not report.ok or report.state != "ready":
        raise RuntimeError(report)
    print(report.plot, report.quality)

    with client.direct("smu") as source:
        source.ramp_output(0.02, type_str="volt")
        current = source.sense("curr")
        if current is not None and current < 0.00003:
            source.uni_output(0.03, type_str="volt")
            print(source.sense("curr"))
        source.output_switch("off")
    print(client.result(source.id))
    comparison = client.compare([run.id, source.id])
    if not comparison.ok:
        raise RuntimeError(comparison)
    print(comparison.plot, comparison.replay)
finally:
    done.set()
    thread.join()
    client.end_session()
```

人工可以随时从原进程调用 `session.reclaim()`。若驱动正在阻塞，可先调用 `session.reclaim(wait=False)`，再查 `session.status()`。等待 `closed` 为真并核对 `output` 和 `alerts`。输出未知时必须人工检查。`session.result(run_id)` 在原进程仍可用。结束请求的确认只表示已接受，关断结果以控制端及存档为准。

## 授权规则

| 参数 | 规则 |
| --- | --- |
| `modes` | 只列授权的模式。`volt` 用 V 加源、A 保护和测量，`curr` 用 A 加源、V 保护和测量。每种模式分别填写 `lower`、`upper`、固定 `compliance`。默认不允许切换，列出两个模式才可在轮次间关断后切换。 |
| `transition` | 区间不含零时须明确设为 `True`，核对预览中的 `transition_bounds`。扫描区间以外只允许往返零点的过渡。 |
| `max_step`、`min_interval_s` | 每模式单步默认取扫描跨度的 1% 和 `safe_step` 中较小者。全局最短间隔默认 0.2 秒。Recipe 和 `ramp_output` 自动插入过渡步。`uni_output` 超步长即拒绝。 |
| `allow_pulse` | 默认关闭。只有该模式获准且在 `uni_output` 或 `sample_at` 显式标记的脉冲边沿才可超出 `max_step`。 |
| `max_wait_s` | 由人工批准每个样点前可静置的最长时间。未授权时不安排静置。 |
| `call_hold_s` | 每模式轮内保持上限，无预设秒数。未填时加源调用返回前回零关闭，单独读数不会开源。 |
| `hold_s` | 源表只授权轮间最长保持秒数。Agent 按本轮模式在 `lower` 到 `upper` 内选择 `hold_value`，按步长过渡。未选值或超时均回零关断。即使已经关断，独占仍延续到会话结束。 |
| `heartbeat_s`、`disconnect_s`、`stall_s` | 默认 60、180、600 秒。单轮无固定总时长。计划内等待仅排除无进展计时。有效新样本、累计变化连续两次达阈值或无法读取实际输出时由仪器确认的设定值变化才算进展。设定值不能证明实际输出到位。 |
| `max_points`、`max_rounds`、`max_remeasures` | 默认 5000 点、10 轮，每原始轮另有 1 次补测。逐步模式首次实际加源才计轮，只有已接受的采样请求占点数。 |

轮间保持可在 Recipe 方案中传 `hold_value`，或在逐步操作末尾调用 `device.end(hold_value=value)`。CLI 使用 `direct end RUN --hold-value VALUE`，MCP 使用 `direct(action="end", run_id=..., request_id=..., hold_value=...)`。逐步操作需要输出仍开启，通常还需 `call_hold_s`。保持值为 0 仍是开启输出。后台采集按原规则结束关断。旧 Python 授权同时传入 `hold_s`、`hold_value` 时仍固定保持值。

仅在用户明确指示具体字段和值后，Agent 可在整组空闲且无保持时调用 `client.set_session_limits({"max_points": 6000}, user_approved=True)`，或使用同名 MCP 工具、`pyflexlab-ai set-session-limits --max-points 6000 --user-approved`。仅开放 `max_points`、`max_rounds`、`max_remeasures`、`max_wait_s` 和 `stall_s`。更改作用于当前授权的全部成员和同一 Host 进程的后续授权。Python 后续显式配置优先。不会重置已用配额，不写入默认配置，重启 Host 进程恢复默认。修改记录保存在会话归档中。确认由 Agent 传达，库无法独立验证聊天内容。

预检不会调用仪器或创建轮次文件。执行时再次校验。预检拒绝后可修正，发生运行故障、人工停止或超时后必须重新授权。重发同一请求必须使用原请求编号和原参数。Python 逐步调用允许显式传入 `request_id`，省略时每次生成新编号。

## 数据和补测

`项目/AI/会话号/session.json` 保存授权快照和结束信息。每轮独立的 `data.csv`、`metadata.json` 保存命令、目标、回读、单位、点号、缺失和关断情况。`actual` 为空代表没有实测源输出，`tripped` 为空代表保护触发状态未知。`start` 和 `direct begin` 返回的 `archive` 指向本轮目录。仅查询状态的轮次不产生实验文件。

只有采集层明确报告 `SampleMissing("已知原因")` 且仪器与保护复核通过才可补测。通信异常、无效数值、落盘不一致均会撤销授权。若第 3 点缺失，可以提交下例。受扫描历史影响时保留原路径上的更多点，并写明理由。补测关联原始点号，原始记录不覆盖。

```json
{"mode":"volt","unit":"V","points":[0.02],"retry_of":"原始运行编号","point_ids":[3],"missing_ids":[3],"reason":"独立定点，补采原第 3 点"}
```

## AI 数据检查与绘图

逐步操作可以在开始时选择是否自动分析，例如 `client.direct("drain", auto_analysis=False)` 或 `pyflexlab-ai direct begin drain --no-auto-analysis --request-id a`。使用 `True` 或 `--auto-analysis` 则主动要求自动分析。以下为未指定时的行为。

控制端需要能从 `pyomnix.mcp` 导入 `inspect_dataset`、`compare_series` 和 `render_scientific_plot` 的 PyOmnix 版本。新接口只在 AI 分析时导入，无需运行 MCP 服务。

多仪器组中的直接操作和新增型号按需分析，结束后 `analysis_state` 为 `on_request`。Agent 可直接使用 `client.result(id).data` 和命令记录，选择时间窗、对齐方法与图形。需要基础报告时调用 `client.analysis(id)`，新增型号只返回各测量量的描述统计，纯加源没有读数时跳过。已有单源 I–V 接口与 Recipe 仍自动分析。后台分析不发仪器命令，不占轮数。等待报告时外部运行程序仍须发送心跳。

- `client.status(id)` 的 `analysis_state` 和 `client.result(id)` 的 `analysis` 可查看进度。`client.analysis(id)` 等待报告，人工收回后在原进程用 `session.analysis(id)` 查看。没有样本时返回 `skipped`，不生成空图。分析失败返回 `failed` 和原因，测量状态独立保留。
- `quality` 给出落盘数据检查结果。报告还列出缺失点、未知保护状态次数和重复目标数。`branches` 按采集顺序给出起止点号和方向（1 上扫、−1 下扫、0 恒定），转折点可共用，缺口两侧分开。缺点时预览只画散点。中止后的部分数据带有 `measurement_state` 和 `stop_reason`，报告就绪不代表测量完成。
- 单源扫描的 `iv.png` 优先以实测源输出为横轴。只要有源输出未回读，整张图使用明确标注的设定值。同一目标重复采样时改用自首个有效样本起的时间，输出 `time_series.csv`、`time_series.png` 和描述统计。恒压看 I–t，恒流看 V–t。多轮 `compare` 仍用于同一台源表的 I–V 扫描。
- `client.compare([id1, id2, ...])` 按需对比同一会话、同一源模式、已有样本的不同已结束轮次。保留各轮采样顺序和独立横坐标。结果在 `comparisons/对比号/`，相同顺序的请求复用结果。`comparison.png` 是统一样式预览。`replay/` 包含独立样式的 PNG、PDF、处理后数据、元数据及重绘脚本。在该目录运行 `python analysis.py 新目录` 可复现其中的图。

命令行使用 `pyflexlab-ai analysis RUN` 和 `pyflexlab-ai compare RUN1 RUN2`，只接受运行编号。

## 实机开放与局限

- 人工配置有限的通信超时、固定源及测量量程、单一互补直流测量功能。2400 关闭保护与量程联动。先核对负载、保护与关断路径。模式切换也须核对各自配置。真机每个模式还须人工填写按当前分辨率与噪声确认的 `change_threshold`。没有验证过的阈值不会自动套用。
- 开发阶段可在人工在场并批准后，通过 `host.preview(limits, supervised=True)`、`host.authorize(review)` 和 `Client.operator(session)` 做本进程验收。此模式不创建网络端口或凭据。逐项核实整轮与逐步路径、命令间隔、实际读数、保护和触发查询、越界拒绝、人工收回、回零、输出开关回读、数据完整性。记录型号、模式、负载、参数和结果。此操作不会自动放行。
- 日常实验直接使用 `host.preview(limits)`，核对后由人工调用 `host.authorize(review)`。仅在已知不支持触发查询且有依据时，人工才可同时指定 `unsupported={模式: 依据}` 和该模式的 `allow_unknown_trip=True`。查询中断不会启用例外。
- 控制端仅监听本机，凭据保存在临时文件，撤销时作废。库级独占仅覆盖同进程、受保护的封装及可识别的 VISA 地址。原始驱动句柄、其他进程、地址别名和任意代码不受完整隔离。驱动卡死、进程崩溃或硬件断联时无法保证软件及时关断。
- 适配命令核对可参阅 [2400 手册](https://download.tek.com/manual/2400S-900-01_K-Sep2011_User.pdf)、[2450 手册](https://download.tek.com/manual/2450-901-01_D_May_2015_Ref.pdf) 和 [6430 手册](https://download.tek.com/manual/6430-901-01F_Jan2008_Ref.pdf)。开发时核对固件兼容性、命令支持、回读精度和关断行为。

运行 `pyflexlab-ai --help` 或 `python -m pyflexlab_ai --help`。完整 Agent 步骤见 [SKILL.md](../SKILL.md)。安装包内可用 `importlib.resources.files("pyflexlab.ai") / "skills" / "pyflexlab-measure"` 定位 Skill 目录。
