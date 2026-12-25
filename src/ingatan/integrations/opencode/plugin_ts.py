"""Self-contained OpenCode TypeScript plugin for automatic brief injection and turn capture.

One file for both plugin interfaces, which share nothing but the file's place: OpenCode 1
(from 1.18.29) calls `server` of the default export and reads hooks from what it returns;
OpenCode 2 calls `setup` and does not run plugins of the first kind at all.
"""

from __future__ import annotations

import json
from collections.abc import Mapping

__all__ = ["PLUGIN_VERSION", "render_opencode_plugin"]

# In the first line of the file. Version 1 gave OpenCode 1 the brief for the title of a
# session only, and nothing at all to OpenCode 2.
PLUGIN_VERSION = 2

_TEMPLATE = """// ingatan-plugin-version: __VERSION__
import { execFile, spawn, spawnSync } from "node:child_process";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);
const INGATAN_CMD = __INGATAN_CMD__;
const BASE_ENV = __BASE_ENV__;

type Part = { type?: string; text?: string; messageID?: string; sessionID?: string };

const CAPTURE_ARGS = ["episode", "capture", "--stdin-json", "--quiet-unscoped", "--json"];
// `opencode run` of OpenCode 1 leaves at once when the turn is over, before a child process
// has been handed its input.
const HEADLESS = process.argv.slice(2).includes("run");

const MAX_SESSIONS = 128;
const MAX_MESSAGES = 512;
const MAX_TURNS = 512;
const CONTEXT_TAG_RE = /<\\s*\\/?\\s*ingatan-context\\s*>/gi;

const briefPromises = new Map<string, Promise<string>>();
const childSessions = new Set<string>();
const running = new Set<Promise<void>>();
const lastUserBySession = new Map<string, { text: string; turnKey: string }>();
const assistantMessageIds = new Set<string>();
const assistantTextByMsg = new Map<string, { sessionID: string; text: string }>();
const capturedTurnKeys = new Set<string>();

function setBounded<K, V>(map: Map<K, V>, key: K, value: V, limit: number): void {
  if (map.has(key)) {
    map.delete(key);
  } else if (map.size >= limit) {
    const oldest = map.keys().next().value;
    if (oldest !== undefined) map.delete(oldest);
  }
  map.set(key, value);
}

function addBounded<T>(set: Set<T>, value: T, limit: number): void {
  if (set.has(value)) {
    set.delete(value);
  } else if (set.size >= limit) {
    const oldest = set.values().next().value;
    if (oldest !== undefined) set.delete(oldest);
  }
  set.add(value);
}

function neutralizeContextTags(text: string): string {
  return text.replace(CONTEXT_TAG_RE, "[ingatan-context]");
}

function childEnv(): NodeJS.ProcessEnv {
  return { ...process.env, ...BASE_ENV };
}

function extractTextFromParts(parts: unknown): string {
  if (!Array.isArray(parts)) return "";
  const chunks: string[] = [];
  for (const part of parts) {
    if (part && typeof part === "object" && (part as Part).type === "text") {
      const text = (part as Part).text;
      if (typeof text === "string" && text.trim()) {
        chunks.push(text.trim());
      }
    }
  }
  return chunks.join("\\n").trim();
}

// The wrapped brief of a session, fetched once. A subagent gets the facts without the offer of
// episodes to digest, which would count as shown.
function fetchBrief(cwd: string, sessionID: string, child: boolean): Promise<string> {
  const existing = briefPromises.get(sessionID);
  if (existing) {
    return existing;
  }
  const promise = (async () => {
    try {
      const { stdout } = await execFileAsync(
        INGATAN_CMD,
        child ? ["brief", "--json"] : ["brief", "--json", "--offer-episodes"],
        { cwd, env: childEnv(), timeout: 8000, maxBuffer: 512 * 1024 },
      );
      const parsed = JSON.parse(stdout || "{}");
      const brief = typeof parsed.brief === "string" ? parsed.brief.trim() : "";
      return brief
        ? `<ingatan-context>\\n${neutralizeContextTags(brief)}\\n</ingatan-context>`
        : "";
    } catch {
      return "";
    }
  })();
  setBounded(briefPromises, sessionID, promise, MAX_SESSIONS);
  return promise;
}

function captureEpisode(
  cwd: string,
  userText: string,
  assistantText: string,
  sessionID: string,
): Promise<void> {
  const done = saveEpisode(cwd, userText, assistantText, sessionID);
  running.add(done);
  return done.finally(() => running.delete(done));
}

async function saveEpisode(
  cwd: string,
  userText: string,
  assistantText: string,
  sessionID: string,
): Promise<void> {
  const input = JSON.stringify({
    user_text: userText,
    assistant_text: assistantText,
    session_id: sessionID,
  });
  try {
    if (HEADLESS) {
      spawnSync(INGATAN_CMD, CAPTURE_ARGS, {
        cwd,
        env: childEnv(),
        input,
        stdio: ["pipe", "ignore", "ignore"],
        timeout: 15000,
        windowsHide: true,
      });
      return;
    }
    await new Promise<void>((resolve) => {
      const child = spawn(
        INGATAN_CMD,
        CAPTURE_ARGS,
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
      child.stdin.write(input);
      child.stdin.end();
    });
  } catch {
  }
}

// ---- OpenCode 1

async function hooksV1({ directory, client }: { directory?: string; client?: any }) {
  const cwd = directory || process.cwd();
  let turnCounter = 0;

  // The prompt of a subagent's session was written by the agent, not by a person.
  async function isChild(sessionID: string): Promise<boolean> {
    if (childSessions.has(sessionID)) return true;
    try {
      const found = await client?.session?.get?.({ path: { id: sessionID } });
      if (!found?.data?.parentID) return false;
      addBounded(childSessions, sessionID, MAX_SESSIONS);
      return true;
    } catch {
      return false;
    }
  }

  return {
    "chat.message": async (
      input: { sessionID?: string; messageID?: string },
      output: { message?: { id?: string }; parts?: Part[] },
    ) => {
      const sessionID = input?.sessionID || "default";
      const text = extractTextFromParts(output?.parts);
      if (text && !(await isChild(sessionID))) {
        turnCounter += 1;
        const turnKey = `${sessionID}:${input?.messageID || output?.message?.id || turnCounter}`;
        setBounded(lastUserBySession, sessionID, { text, turnKey }, MAX_SESSIONS);
      }
    },

    // Runs for every request to the model, each with a system prompt built anew: what is
    // not added again is gone after the first tool call.
    "experimental.chat.system.transform": async (
      input: { sessionID?: string },
      output: { system?: string[] },
    ) => {
      if (!input?.sessionID || !Array.isArray(output?.system)) return;
      const child = await isChild(input.sessionID);
      const block = await fetchBrief(cwd, input.sessionID, child);
      if (block) output.system.push(block);
    },

    event: async ({ event }: { event?: { type?: string; properties?: Record<string, any> } }) => {
      const kind = event?.type;
      const props = event?.properties || {};
      if (kind === "message.updated") {
        const info = props.info;
        if (info && info.role === "assistant" && typeof info.id === "string") {
          addBounded(assistantMessageIds, info.id, MAX_MESSAGES);
        }
      } else if (kind === "message.part.updated") {
        const part = props.part as Part | undefined;
        if (
          part &&
          part.type === "text" &&
          typeof part.text === "string" &&
          typeof part.messageID === "string" &&
          assistantMessageIds.has(part.messageID)
        ) {
          const sid = typeof part.sessionID === "string" ? part.sessionID : "default";
          setBounded(
            assistantTextByMsg,
            part.messageID,
            { sessionID: sid, text: part.text.trim() },
            MAX_MESSAGES,
          );
        }
      } else if (kind === "session.idle") {
        const sessionID = typeof props.sessionID === "string" ? props.sessionID : "default";
        const userEntry = lastUserBySession.get(sessionID);
        if (!userEntry || capturedTurnKeys.has(userEntry.turnKey)) return;
        let reply = "";
        for (const [msgId, entry] of assistantTextByMsg.entries()) {
          if (entry.sessionID === sessionID && entry.text) {
            reply = entry.text;
            assistantTextByMsg.delete(msgId);
            assistantMessageIds.delete(msgId);
          }
        }
        addBounded(capturedTurnKeys, userEntry.turnKey, MAX_TURNS);
        await captureEpisode(cwd, userEntry.text, reply, sessionID);
      }
    },
  };
}

// ---- OpenCode 2

type Turn = { ids: Set<string>; prompts: string[]; reply: string };

async function setupV2(ctx: any) {
  const cwd = ctx?.location?.directory || process.cwd();
  const turns = new Map<string, Turn>();
  const stop = new AbortController();

  async function isChild(sessionID: string): Promise<boolean> {
    if (childSessions.has(sessionID)) return true;
    try {
      if (!(await ctx.session.get({ sessionID }))?.parentID) return false;
      addBounded(childSessions, sessionID, MAX_SESSIONS);
      return true;
    } catch {
      return false;
    }
  }

  await ctx.session.hook("prompt", async (event: any) => {
    const text = typeof event?.prompt?.text === "string" ? event.prompt.text.trim() : "";
    if (!text || (await isChild(event.sessionID))) return;
    const turn = turns.get(event.sessionID) || { ids: new Set(), prompts: [], reply: "" };
    if (turn.ids.has(event.messageID)) return; // the hook may run again for one prompt
    turn.ids.add(event.messageID);
    turn.prompts.push(text);
    setBounded(turns, event.sessionID, turn, MAX_SESSIONS);
  });

  await ctx.session.hook("context", async (event: any) => {
    const block = await fetchBrief(cwd, event.sessionID, await isChild(event.sessionID));
    if (block) event.system.push({ type: "text", text: block });
  });

  const finish = (sessionID: string) => {
    const turn = turns.get(sessionID);
    if (!turn) return;
    turns.delete(sessionID);
    void captureEpisode(cwd, turn.prompts.join("\\n\\n"), turn.reply, sessionID);
  };
  const types = [
    "session.text.ended",
    "session.execution.succeeded",
    "session.execution.failed",
    "session.execution.interrupted",
  ];
  void (async () => {
    for await (const event of ctx.event.subscribe({ types, signal: stop.signal })) {
      const data = event?.data;
      const turn = turns.get(data?.sessionID);
      if (!turn) continue;
      if (event.type !== "session.text.ended") finish(data.sessionID);
      else if (typeof data.text === "string" && data.text.trim()) turn.reply = data.text.trim();
    }
  })().catch(() => {});

  // `opencode run` ends right after the turn: wait for what is being saved.
  return async () => {
    stop.abort();
    for (const sessionID of [...turns.keys()]) finish(sessionID);
    await Promise.allSettled([...running]);
  };
}

export default { id: "ingatan", server: hooksV1, setup: setupV2 };
"""


def render_opencode_plugin(cmd: str, env: Mapping[str, str]) -> str:
    return (
        _TEMPLATE.replace("__VERSION__", str(PLUGIN_VERSION))
        .replace("__INGATAN_CMD__", json.dumps(cmd, ensure_ascii=False))
        .replace("__BASE_ENV__", json.dumps(dict(env), ensure_ascii=False))
        .lstrip("\n")
    )
