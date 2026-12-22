# Set up PyFlexLab for an AI agent

Activate the Conda environment that contains PyFlexLab and PyOmnix. Choose
one of the setup methods below. Setup reuses the packages in your Conda
environment and installs any missing MCP dependencies in a separate virtual
environment. The first run may need network access.

## Choose the installation scope

| Command | Skill directory | MCP configuration |
| --- | --- | --- |
| `pyflexlab-ai setup --global` | `~/.codex/skills/pyflexlab-measure` | `~/.codex/config.toml` |
| `pyflexlab-ai setup --local` | `./.agents/skills/pyflexlab-measure` | `./.codex/config.toml` |

Global setup uses `CODEX_HOME` when set. It makes the tools available across
projects for this user. There is no need to open the home directory.
Local setup uses the current directory by default. Bare `setup` is local.
Use `--project DIR` to specify another existing local workspace.
For access without Python Kernel tools, add `--structured-only`.

Setup links the Skill directory to the installed package. If directory
symlinks are unavailable, setup reports the error. To explicitly install a
copy, add `--copy-skill` and repeat that command after package upgrades.
Keep the environment available. Editing a linked Skill edits the package.
Conflicting MCP entries, links and manually changed copies require review.

For multiple computers sharing data, run global setup on each computer, or
use a separate local workspace outside the sync folder on each one. Avoid
duplicate global and local registrations. The old shared setup flags and
versioned launchers are retired. Setup does not migrate the old workspace.
An old project configuration may override a user registration, so open a
workspace without that configuration. Data still goes to `flow.proj_path`.

## Verify setup and hand off an experiment

Setup uses a temporary `SimMeter` without a physical instrument or grant.
Check `scope`, `skill_mode`, `skill`, `config` and `output` in the report.
Open a new Codex session in your chosen workspace. For local setup, open
and trust the directory reported in `project`. Verify that Codex discovers
both the Skill and the `pyflexlab` MCP server.

Start with the [pyflexlab-measure Skill](../pyflexlab/ai/skills/pyflexlab-measure/SKILL.md).
An operator must authorize each new experiment and provide the session file
path to the agent. Setup alone grants no access to instruments.

## Choosing a measurement method

The Agent can combine ordinary Recipes, independent Python, direct measurements,
device-side programs, PyVISA and custom files within a grant. The independent
Kernel provides `client` and `proj_path`. For regular `MeasurementRecipe` objects,
use `pyflexlab.ai.AgentFlow(client)` to record fresh files without registering
another project. The Host can enforce only the operations sent through it.
For independent I/O the Agent checks the limits, coordinates access, records
data and verifies shutdown. See the [worked examples](../pyflexlab/ai/skills/pyflexlab-measure/references/interactive.md#independent-instrument-access).

## Operator panel

With PyQt6 installed in the operator environment, call
`panel = flow.launch_agent_gui()` after loading the instruments into the
existing `MeasureFlow`. The separate window uses the existing Python process
for instrument access. Keep that process running. Leave faulty instruments
unselected and confirm the safety limits before handoff. Model and mode
validation belongs to development. No records are required on a new computer.
See the [panel and handoff instructions](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md#仪器授权面板).
The external agent runtime must still supply its own heartbeat.

## Operator references

The [operator guide](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md)
is available in the Skill under `references/operator.md`. It is written in Chinese.

- [Local setup](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md#%E9%A6%96%E6%AC%A1%E5%9C%A8%E5%AE%9E%E9%AA%8C%E7%94%B5%E8%84%91%E4%B8%8A%E9%85%8D%E7%BD%AE)
- [Multiple computers and file protection](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md#%E5%A4%9A%E5%8F%B0%E7%94%B5%E8%84%91%E4%B8%8E%E6%96%87%E4%BB%B6%E4%BF%9D%E6%8A%A4)
- [Practice with a simulator](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md#%E5%85%88%E8%BF%90%E8%A1%8C%E6%A8%A1%E6%8B%9F)
- [Authorization rules](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md#%E6%8E%88%E6%9D%83%E8%A7%84%E5%88%99)
- [Hardware validation and limitations](../pyflexlab/ai/skills/pyflexlab-measure/references/operator.md#%E5%AE%9E%E6%9C%BA%E5%BC%80%E6%94%BE%E4%B8%8E%E5%B1%80%E9%99%90)
