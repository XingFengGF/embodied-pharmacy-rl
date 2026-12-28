// switchboard:plugin — managed by `switchboard init`; edits are overwritten.
// Carries OpenCode plugin events to the Switchboard hook surface: node
// .switchboard/hook.mjs <mode>, JSON on stdin, Claude-shaped JSON out. Identity
// rides the clone token that hook.mjs attaches — nothing here is a credential.
import { spawn } from "node:child_process"
import { existsSync } from "node:fs"
import { dirname, join } from "node:path"

const HOOK_TIMEOUT_MS = 8000

// OpenCode may be started in a subdirectory; the hook bundle is at the repo root.
function findRoot(directory) {
  for (let dir = directory; ; dir = dirname(dir)) {
    if (existsSync(join(dir, ".switchboard", "hook.mjs"))) return dir
    if (dirname(dir) === dir) return directory
  }
}

function runHook(root, mode, payload) {
  return new Promise((resolve) => {
    let settled = false
    const done = (v) => { if (!settled) { settled = true; resolve(v) } }
    let child
    try {
      // "node", not process.execPath: OpenCode is a compiled binary, so that is OpenCode itself.
      child = spawn("node", [join(root, ".switchboard", "hook.mjs"), mode, "--agent", "opencode"], {
        cwd: root,
        stdio: ["pipe", "pipe", "ignore"],
      })
    } catch {
      return done(null)
    }
    let out = ""
    child.stdout.on("data", (c) => { out += c })
    child.on("error", () => done(null))
    child.on("close", () => {
      try { done(out.trim() ? JSON.parse(out) : null) } catch { done(null) }
    })
    const timer = setTimeout(() => { try { child.kill("SIGKILL") } catch {} done(null) }, HOOK_TIMEOUT_MS)
    if (typeof timer.unref === "function") timer.unref()
    child.stdin.on("error", () => done(null))
    try { child.stdin.end(JSON.stringify(payload)) } catch { done(null) }
  })
}

// What both versions do. `addContext` puts text in the conversation without
// starting a turn; `startTurn` sends it as a prompt.
function bridge(directory, { addContext, startTurn }) {
  const root = findRoot(directory)
  const registered = new Map() // session id -> its registration, which parallel tool calls all wait for
  const hook = (mode, sessionID, more) => runHook(root, mode, { session_id: sessionID, cwd: directory, ...more })

  async function passContext(sessionID, res) {
    const text = res && res.hookSpecificOutput && res.hookSpecificOutput.additionalContext
    if (typeof text !== "string" || text.length === 0) return
    try { await addContext(sessionID, text) } catch {}
  }

  function start(sessionID) {
    if (!sessionID) return
    if (!registered.has(sessionID)) {
      registered.set(sessionID, hook("session-start", sessionID).then((res) => passContext(sessionID, res)))
    }
    return registered.get(sessionID)
  }

  return {
    registered,
    start,
    async beforeTool(sessionID, tool, args) {
      await start(sessionID)
      const res = await hook("pre-tool-use", sessionID, { tool_name: tool, tool_input: args })
      await passContext(sessionID, res)
      const hso = res && res.hookSpecificOutput
      if (hso && hso.permissionDecision === "deny") {
        // Throwing is OpenCode's block; the reason reaches the model as the tool error.
        throw new Error(typeof hso.permissionDecisionReason === "string" && hso.permissionDecisionReason.length > 0
          ? hso.permissionDecisionReason
          : "switchboard denied this tool call")
      }
    },
    async afterTool(sessionID, tool, args) {
      await passContext(sessionID, await hook("post-tool-use", sessionID, { tool_name: tool, tool_input: args }))
    },
    async idle(sessionID) {
      if (!sessionID) return
      const res = await hook("stop", sessionID)
      if (res && res.decision === "block" && typeof res.reason === "string" && res.reason.length > 0) {
        // A delivered prompt STARTS a turn — that is delivery, the same contract
        // as Claude's stop decision:block. The hub marks it delivered, so the
        // idle that follows this turn cannot re-deliver the same words.
        try { await startTurn(sessionID, res.reason) } catch {}
      }
    },
    async end(sessionID) {
      if (!sessionID) return
      registered.delete(sessionID)
      await hook("session-end", sessionID)
    },
  }
}

// OpenCode 1.x.
export const SwitchboardPlugin = async ({ client, directory }) => {
  const prompt = (id, body) => client.session.prompt({ path: { id }, body })
  const b = bridge(directory, {
    addContext: (id, text) => prompt(id, { noReply: true, parts: [{ type: "text", text }] }),
    startTurn: (id, text) => prompt(id, { parts: [{ type: "text", text }] }),
  })
  return {
    "tool.execute.before": (input, output) => b.beforeTool(input.sessionID, input.tool, output.args),
    "tool.execute.after": (input) => b.afterTool(input.sessionID, input.tool, input.args),
    event: async ({ event }) => {
      if (!event || typeof event.type !== "string") return
      const props = event.properties || {}
      const id = props.sessionID || props.sessionId || (props.info && props.info.id)
      if (event.type === "session.created") await b.start(id)
      else if (event.type === "session.idle") await b.idle(id)
      else if (event.type === "session.deleted") await b.end(id)
    },
  }
}

// OpenCode 2.x.
async function setup(ctx) {
  const directory = ctx.location.directory
  const b = bridge(directory, {
    addContext: (sessionID, text) => ctx.session.synthetic({ sessionID, text, resume: false }),
    startTurn: (sessionID, text) => ctx.session.prompt({ sessionID, text }),
  })
  await ctx.tool.hook("execute.before", (e) => b.beforeTool(e.sessionID, e.tool, e.input))
  await ctx.tool.hook("execute.after", (e) => b.afterTool(e.sessionID, e.tool, e.input))

  const stop = new AbortController()
  const types = ["session.created", "session.execution.succeeded", "session.deleted"]
  void (async () => {
    // The stream covers every project this server has open, so only our own sessions count.
    for await (const event of ctx.event.subscribe({ types, signal: stop.signal })) {
      const id = event.data && event.data.sessionID
      if (event.type === "session.created") {
        const at = event.data && event.data.location
        if (at && at.directory === directory) await b.start(id)
      } else if (!b.registered.has(id)) continue
      else if (event.type === "session.deleted") await b.end(id)
      else await b.idle(id)
    }
  })().catch(() => {})
  return () => stop.abort()
}

export default { id: "switchboard", server: SwitchboardPlugin, setup }
