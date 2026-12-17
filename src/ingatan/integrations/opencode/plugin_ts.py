"""Self-contained OpenCode TypeScript plugin for automatic brief injection and turn capture."""

from __future__ import annotations

import json
from collections.abc import Mapping

__all__ = ["render_opencode_plugin"]

_TEMPLATE = """// ingatan-plugin-version: 1
import { execFile, spawn } from "node:child_process";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);
const INGATAN_CMD = __INGATAN_CMD__;
const BASE_ENV = __BASE_ENV__;

type Part = { type?: string; text?: string; messageID?: string; sessionID?: string };

const MAX_SESSIONS = 128;
const MAX_MESSAGES = 512;
const MAX_TURNS = 512;
const CONTEXT_TAG_RE = /<\\s*\\/?\\s*ingatan-context\\s*>/gi;

const briefPromises = new Map<string, Promise<string>>();
const injectedSessions = new Set<string>();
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

function fetchBrief(cwd: string, sessionID: string): Promise<string> {
  const existing = briefPromises.get(sessionID);
  if (existing) {
    return existing;
  }
  const promise = (async () => {
    try {
      const { stdout } = await execFileAsync(
        INGATAN_CMD,
        ["brief", "--json", "--offer-episodes"],
        { cwd, env: childEnv(), timeout: 8000, maxBuffer: 512 * 1024 },
      );
      const parsed = JSON.parse(stdout || "{}");
      return typeof parsed.brief === "string" ? parsed.brief.trim() : "";
    } catch {
      return "";
    }
  })();
  setBounded(briefPromises, sessionID, promise, MAX_SESSIONS);
  return promise;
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
        { cwd, env: childEnv(), stdio: ["pipe", "ignore", "ignore"] },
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

export const IngatanPlugin = async ({ directory }: { directory?: string }) => {
  const cwd = directory || process.cwd();
  let turnCounter = 0;

  return {
    "chat.message": async (
      input: { sessionID?: string; messageID?: string },
      output: { message?: { id?: string }; parts?: Part[] },
    ) => {
      const sessionID = input?.sessionID || "default";
      const text = extractTextFromParts(output?.parts);
      if (text) {
        turnCounter += 1;
        const turnKey = `${sessionID}:${input?.messageID || output?.message?.id || turnCounter}`;
        setBounded(lastUserBySession, sessionID, { text, turnKey }, MAX_SESSIONS);
      }
    },

    "experimental.chat.system.transform": async (
      input: { sessionID?: string },
      output: { system?: string[] },
    ) => {
      const sessionID = input?.sessionID || "default";
      if (injectedSessions.has(sessionID)) return;
      addBounded(injectedSessions, sessionID, MAX_SESSIONS);
      const brief = await fetchBrief(cwd, sessionID);
      if (!brief || !Array.isArray(output?.system)) return;
      const safeBrief = neutralizeContextTags(brief);
      output.system.push(`<ingatan-context>\\n${safeBrief}\\n</ingatan-context>`);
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
};

export default IngatanPlugin;
"""


def render_opencode_plugin(cmd: str, env: Mapping[str, str]) -> str:
    return (
        _TEMPLATE.replace("__INGATAN_CMD__", json.dumps(cmd, ensure_ascii=False))
        .replace("__BASE_ENV__", json.dumps(dict(env), ensure_ascii=False))
        .lstrip("\n")
    )
