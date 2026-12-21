# PyFlexLab 实验电脑配置

多台 Windows 实验电脑共用 OneDrive 时，在每台电脑激活实验环境，依次运行 `pyflexlab-ai setup --shared`，等同步完成再配置下一台。已设置输出数据库时会自动使用 `PYLAB_DB_OUT/codex`，在 Codex 打开并信任返回的 `project` 目录。各样品数据仍按 `flow.proj_path` 归档。版本不一致会阻止启动，升级须显式确认。详见[多机配置与文件确认](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md#多台电脑与文件保护)。

激活已安装当前 PyFlexLab 和 PyOmnix 的 Conda 环境，进入要在 Codex 打开的实验目录，执行 `pyflexlab-ai setup`。首次配置需要能获取缺少的 MCP 依赖。仅读取 Conda 中已有的库，额外依赖安装到专用环境。配置过程中仅使用模拟表，不需要真实设备和授权文件。

请阅读随库分发的[完整人工交接与测量指南](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md)，包含[本机配置](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md#首次在实验电脑上配置)、[模拟练习](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md#先运行模拟)、[授权规则](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md#授权规则)和[真机验收](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md#实机开放与局限)。

Agent 的入口为 [pyflexlab-measure](../pyflexlab/ai/skills/pyflexlab-measure/SKILL.md)。部署后，实验目录中 `.agents/skills/pyflexlab-measure/references/operator.md` 是同一份指南。新实验仍需人工逐次交接。
