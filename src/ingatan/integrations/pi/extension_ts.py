"""Self-contained Pi Code TypeScript extension for brief injection and turn capture."""

from __future__ import annotations

import json
from collections.abc import Mapping

__all__ = ["EXTENSION_VERSION", "render_pi_extension"]

# In the first line of the file. Version 1 gave the brief to the first turn of a session only.
EXTENSION_VERSION = 2

_TEMPLATE = """// ingatan-extension-version: __VERSION__
import { execFile, spawn } from "node:child_process";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);
const INGATAN_CMD = __INGATAN_CMD__;
const BASE_ENV = __BASE_ENV__;
const CONTEXT_TAG_RE = /<\\s*\\/?\\s*ingatan-context\\s*>/gi;

function neutralizeContextTags(text: string): string {
  return text.replace(CONTEXT_TAG_RE, "[ingatan-context]");
}

function childEnv(): NodeJS.ProcessEnv {
  return { ...process.env, ...BASE_ENV };
}

function intArg(value: unknown): string | null {
  return typeof value === "number" && Number.isInteger(value) ? String(value) : null;
}

type RunResult = { ok: boolean; stdout: string; stderr: string };

async function runIngatan(args: string[], cwd: string): Promise<RunResult> {
  try {
    const { stdout, stderr } = await execFileAsync(INGATAN_CMD, args, {
      cwd,
      env: childEnv(),
      timeout: 15000,
      maxBuffer: 1024 * 1024,
    });
    return { ok: true, stdout: stdout || "", stderr: stderr || "" };
  } catch (err: any) {
    return {
      ok: false,
      stdout: typeof err?.stdout === "string" ? err.stdout : "",
      stderr: typeof err?.stderr === "string" ? err.stderr : String(err?.message || err),
    };
  }
}

async function captureEpisode(
  cwd: string,
  userText: string,
  assistantText: string,
  sessionID: string,
): Promise<void> {
  try {
    await new Promise<void>((resolve) => {
      const child = spawn(
        INGATAN_CMD,
        ["episode", "capture", "--stdin-json", "--quiet-unscoped", "--json"],
        {
          cwd,
          env: childEnv(),
          stdio: ["pipe", "ignore", "ignore"],
          // In a process group of its own: a headless run ends, and takes its group with
          // it, right after the turn that is being saved.
          detached: true,
          windowsHide: true,
        },
      );
      const timer = setTimeout(() => {
        try {
          child.kill();
        } catch {
        }
        resolve();
      }, 15000);
      child.stdin.on("error", () => {});
      child.on("error", () => {
        clearTimeout(timer);
        resolve();
      });
      child.on("close", () => {
        clearTimeout(timer);
        resolve();
      });
      child.stdin.write(
        JSON.stringify({
          user_text: userText,
          assistant_text: assistantText,
          session_id: sessionID,
        }),
      );
      child.stdin.end();
    });
  } catch {
  }
}

function extractMessageText(content: unknown): string {
  if (typeof content === "string") return content.trim();
  if (!Array.isArray(content)) return "";
  const parts: string[] = [];
  for (const block of content) {
    if (block && typeof block === "object" && (block as any).type === "text") {
      const txt = (block as any).text;
      if (typeof txt === "string" && txt.trim()) parts.push(txt.trim());
    }
  }
  return parts.join("\\n").trim();
}

async function fetchBrief(cwd: string): Promise<string> {
  const res = await runIngatan(["brief", "--json", "--offer-episodes"], cwd);
  if (!res.ok || !res.stdout.trim()) return "";
  try {
    const parsed = JSON.parse(res.stdout);
    const brief = typeof parsed.brief === "string" ? parsed.brief.trim() : "";
    return brief
      ? `<ingatan-context>\\n${neutralizeContextTags(brief)}\\n</ingatan-context>`
      : "";
  } catch {
    return "";
  }
}

function textResult(text: string) {
  return { content: [{ type: "text", text }], details: {} };
}

export default function (pi: any) {
  let brief: Promise<string> | null = null;
  let sessionId = "pi-session";
  let turn: { cwd: string; prompts: string[]; reply: string } | null = null;

  async function saveTurn(): Promise<void> {
    const done = turn;
    turn = null;
    if (!done || done.prompts.length === 0) return;
    await captureEpisode(done.cwd, done.prompts.join("\\n\\n"), done.reply, sessionId);
  }

  pi.registerTool({
    name: "ingatan_brief",
    label: "Ingatan Brief",
    description: "Get the Ingatan session-start brief for this workspace.",
    parameters: {
      type: "object",
      properties: {
        budget: { type: "integer", description: "Optional token budget." },
      },
    },
    async execute(_id: string, params: any, _signal: any, _onUpdate: any, ctx: any) {
      const args = ["brief", "--json"];
      const budget = intArg(params?.budget);
      if (budget !== null) args.push("--budget", budget);
      const res = await runIngatan(args, ctx?.cwd || process.cwd());
      return textResult(res.ok ? res.stdout : res.stderr || "Failed to fetch brief.");
    },
  });

  pi.registerTool({
    name: "ingatan_recall",
    label: "Ingatan Recall",
    description: "Search Ingatan memory for facts and document excerpts.",
    parameters: {
      type: "object",
      properties: {
        query: { type: "string", description: "Search keywords (EN/ID synonyms help)." },
        limit: { type: "integer", description: "Maximum facts to return." },
        notes: { type: "integer", description: "Maximum document note excerpts." },
      },
      required: ["query"],
    },
    async execute(_id: string, params: any, _signal: any, _onUpdate: any, ctx: any) {
      const args = ["recall", "--json"];
      const limit = intArg(params?.limit);
      if (limit !== null) args.push("--limit", limit);
      const notes = intArg(params?.notes);
      if (notes !== null) args.push("--notes", notes);
      args.push("--", String(params.query));
      const res = await runIngatan(args, ctx?.cwd || process.cwd());
      return textResult(res.ok ? res.stdout : res.stderr || "Recall failed.");
    },
  });

  pi.registerTool({
    name: "ingatan_remember",
    label: "Ingatan Remember",
    description: "Save a self-contained fact to Ingatan (respects approval mode).",
    parameters: {
      type: "object",
      properties: {
        text: { type: "string", description: "Self-contained fact statement." },
        tier: { type: "string", enum: ["agent", "business", "global"] },
        category: { type: "string", enum: ["fact", "rule", "procedure", "preference"] },
        kind: { type: "string", enum: ["stable", "volatile"] },
        pinned: { type: "boolean" },
        keywords: { type: "array", items: { type: "string" } },
        entities: { type: "array", items: { type: "string" } },
      },
      required: ["text"],
    },
    async execute(_id: string, params: any, _signal: any, _onUpdate: any, ctx: any) {
      const args = ["remember", "--as-agent", "--json"];
      if (params?.tier) args.push("--tier", String(params.tier));
      if (params?.category) args.push("--category", String(params.category));
      if (params?.kind) args.push("--kind", String(params.kind));
      if (params?.pinned) args.push("--pin");
      if (Array.isArray(params?.keywords)) {
        for (const k of params.keywords) args.push("--keyword", String(k));
      }
      if (Array.isArray(params?.entities)) {
        for (const e of params.entities) args.push("--entity", String(e));
      }
      args.push("--", String(params.text));
      const res = await runIngatan(args, ctx?.cwd || process.cwd());
      return textResult(res.stdout || res.stderr || "Remember failed.");
    },
  });

  pi.registerTool({
    name: "ingatan_supersede",
    label: "Ingatan Supersede",
    description: "Replace an outdated fact id with a newer fact id.",
    parameters: {
      type: "object",
      properties: {
        old_id: { type: "string" },
        new_id: { type: "string" },
      },
      required: ["old_id", "new_id"],
    },
    async execute(_id: string, params: any, _signal: any, _onUpdate: any, ctx: any) {
      const res = await runIngatan(
        ["supersede", "--as-agent", "--json", "--", String(params.old_id), String(params.new_id)],
        ctx?.cwd || process.cwd(),
      );
      return textResult(res.stdout || res.stderr || "Supersede failed.");
    },
  });

  pi.registerTool({
    name: "ingatan_confirm",
    label: "Ingatan Confirm",
    description: "Confirm an unverified or overdue fact is still true.",
    parameters: {
      type: "object",
      properties: {
        fact_id: { type: "string" },
        reason: { type: "string" },
      },
      required: ["fact_id"],
    },
    async execute(_id: string, params: any, _signal: any, _onUpdate: any, ctx: any) {
      const args = ["confirm", "--as-agent", "--json"];
      if (params?.reason) args.push("--reason", String(params.reason));
      args.push("--", String(params.fact_id));
      const res = await runIngatan(args, ctx?.cwd || process.cwd());
      return textResult(res.stdout || res.stderr || "Confirm failed.");
    },
  });

  pi.registerTool({
    name: "ingatan_retract",
    label: "Ingatan Retract",
    description: "Retract a fact that was never true with a reason.",
    parameters: {
      type: "object",
      properties: {
        fact_id: { type: "string" },
        reason: { type: "string" },
      },
      required: ["fact_id", "reason"],
    },
    async execute(_id: string, params: any, _signal: any, _onUpdate: any, ctx: any) {
      const res = await runIngatan(
        [
          "retract",
          "--reason",
          String(params.reason),
          "--as-agent",
          "--json",
          "--",
          String(params.fact_id),
        ],
        ctx?.cwd || process.cwd(),
      );
      return textResult(res.stdout || res.stderr || "Retract failed.");
    },
  });

  pi.registerTool({
    name: "ingatan_history",
    label: "Ingatan History",
    description: "Inspect audit history of a fact id, proposal id, or entity.",
    parameters: {
      type: "object",
      properties: {
        target: { type: "string" },
        limit: { type: "integer" },
      },
      required: ["target"],
    },
    async execute(_id: string, params: any, _signal: any, _onUpdate: any, ctx: any) {
      const args = ["history", "--json"];
      const limit = intArg(params?.limit);
      if (limit !== null) args.push("--limit", limit);
      args.push("--", String(params.target));
      const res = await runIngatan(args, ctx?.cwd || process.cwd());
      return textResult(res.stdout || res.stderr || "History failed.");
    },
  });

  pi.on("session_start", async (_event: any, ctx: any) => {
    brief = null;
    const id = ctx?.sessionManager?.getSessionId?.();
    if (typeof id === "string" && id) sessionId = id;
  });

  // The system prompt a handler returns counts for that turn only, so the brief is added in
  // every turn: fetched once per session, and the same text each time.
  pi.on("before_agent_start", async (event: any, ctx: any) => {
    await saveTurn();
    brief ??= fetchBrief(ctx?.cwd || process.cwd());
    const block = await brief;
    if (!block) return undefined;
    const basePrompt = typeof event?.systemPrompt === "string" ? event.systemPrompt : "";
    return { systemPrompt: basePrompt ? `${basePrompt}\\n\\n${block}` : block };
  });

  // One turn can take several runs (a retry, a queued message), each with an `agent_end`.
  pi.on("agent_end", async (event: any, ctx: any) => {
    turn ??= { cwd: ctx?.cwd || process.cwd(), prompts: [], reply: "" };
    for (const msg of Array.isArray(event?.messages) ? event.messages : []) {
      const text = extractMessageText(msg?.content);
      if (!text) continue;
      if (msg.role === "user") turn.prompts.push(text);
      else if (msg.role === "assistant") turn.reply = text;
    }
  });
  // `before_agent_start` and `session_shutdown` save it too: an older Pi has no `agent_settled`.
  pi.on("agent_settled", saveTurn);
  pi.on("session_shutdown", saveTurn);
}
"""


def render_pi_extension(cmd: str, env: Mapping[str, str]) -> str:
    return (
        _TEMPLATE.replace("__VERSION__", str(EXTENSION_VERSION))
        .replace("__INGATAN_CMD__", json.dumps(cmd, ensure_ascii=False))
        .replace("__BASE_ENV__", json.dumps(dict(env), ensure_ascii=False))
        .lstrip("\n")
    )
