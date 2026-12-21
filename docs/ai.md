# Set up PyFlexLab for an AI agent

Activate the Conda environment that contains PyFlexLab and PyOmnix. Choose
one of the setup methods below. Setup reuses the packages in your Conda
environment and installs any missing MCP dependencies in a separate virtual
environment. The first run may need network access.

## Single computer

Run this command from the experiment folder you want to open in Codex.

```shell
pyflexlab-ai setup
```

## Windows computers sharing a OneDrive workspace

Install matching versions of PyFlexLab and PyOmnix on each computer. Activate
the experiment environment and run the following command on one computer at a
time. Wait for OneDrive to finish syncing before configuring the next computer.

```shell
pyflexlab-ai setup --shared
```

If you configured an output database, setup uses `PYLAB_DB_OUT/codex` as the
shared workspace. Otherwise, run the command from the shared folder you want
to use. Each sample's data stays under `flow.proj_path`.

The MCP server checks the local package versions and bundled Skill against
the shared configuration at startup. A mismatch blocks startup. Check the
installed versions and OneDrive sync status first. An operator must explicitly
approve any upgrade to the shared configuration.

## Verify setup and hand off an experiment

Setup tests the connection using a temporary `SimMeter`. It requires no
physical instrument or authorization file. After the check passes, find the
`project` field in the setup report. Open that folder in Codex and trust it.

Start with the [pyflexlab-measure Skill](../pyflexlab/ai/skills/pyflexlab-measure/SKILL.md).
An operator must authorize each new experiment and provide the session file
path to the agent. Setup alone grants no access to instruments.

## Operator panel

With PyQt6 installed in the operator environment, call
`panel = flow.launch_agent_gui()` after loading the instruments into the
existing `MeasureFlow`. The separate window uses the existing Python process
for instrument access. Keep that process running. For physical instruments
pass the operator's existing validation references via `acceptance`.
See the [panel and handoff instructions](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md#仪器授权面板).
The external agent runtime must still supply its own heartbeat.

## Operator references

Setup copies the [operator guide](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md) into
`.agents/skills/pyflexlab-measure/references/operator.md` in the workspace.
The following sections are in Chinese.

- [Local setup](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md#%E9%A6%96%E6%AC%A1%E5%9C%A8%E5%AE%9E%E9%AA%8C%E7%94%B5%E8%84%91%E4%B8%8A%E9%85%8D%E7%BD%AE)
- [Shared workspaces and file protection](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md#%E5%A4%9A%E5%8F%B0%E7%94%B5%E8%84%91%E4%B8%8E%E6%96%87%E4%BB%B6%E4%BF%9D%E6%8A%A4)
- [Practice with a simulator](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md#%E5%85%88%E8%BF%90%E8%A1%8C%E6%A8%A1%E6%8B%9F)
- [Authorization rules](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md#%E6%8E%88%E6%9D%83%E8%A7%84%E5%88%99)
- [Hardware validation and limitations](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md#%E5%AE%9E%E6%9C%BA%E5%BC%80%E6%94%BE%E4%B8%8E%E5%B1%80%E9%99%90)
