<!-- switchboard:start -->
## Switchboard (multi-agent coordination)

Several coding-agent sessions edit this repo in parallel, coordinated by a
Switchboard hub at http://10.161.228.7:7420. The session-start context carries the board —
open tasks, peers, held paths — and is authoritative when the session begins;
a `hub_get_board` call at that point reads the same state again.

Four `hub_*` tools cover the common path:

- `hub_release_scope {taskDone: true, summary: "..."}` when the work is done.
  This call is what runs the build gate and the merge to `switchboard/live` —
  the sync engine has no timer, and unreleased work never reaches the other
  machines.
- `hub_get_board` re-reads the board mid-task, once the seed is stale.
- `hub_send_note {text}` arrives in the other sessions' next hook.
- `hub_request_help {text}` does the same, flagged as a request for help.

An edit may return with a notice that a peer is editing the same file. That
is information, not an obstacle: each session's work lands on its own branch
and the merge is where the two meet. A note to the peer is worth a turn only when the
two changes genuinely interact.

A denial is rare and evidence-backed: adjudicated incompatible intents, a
path that recently produced a real merge conflict, or a hub running strict
leases. The denial names free work — that work is the productive next step.

If a `hub_*` tool answers that it cannot identify the calling session, every
`hub_*` tool accepts this session's id as `sessionId` — the SessionStart
context states the id.

The `switchboard/*` branches belong to the hub — it merges them, and a human
opens the PR from `switchboard/live` to `main`.
<!-- switchboard:end -->

## 新电脑接入 / 环境搭建（AI 请先读）

- 其他电脑首次接入（安装 git/node、clone 仓库、join Switchboard Hub、各 AI 启动方式、故障排查）：读 `01_文档/02_其他电脑接入指南.md`，按步骤执行并完成自检清单。
- 重建 Python 环境（sim=3.13 / yolo=3.12）、硬编码路径约定、运行命令：读 `01_文档/00_环境配置说明.md`。
- Hub 地址、看板链接、join key：见 `07_switchboard/HUB_INFO.md`（该目录被 git 忽略，含密钥，不要提交或外传）。

