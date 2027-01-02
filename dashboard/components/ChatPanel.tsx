"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import Link from "next/link";
import { api, type Brain, type ManagedLocalRunner, type ModelStatus } from "@/lib/api";
import { API_BASE } from "@/lib/backend";
import { authHeaders } from "@/lib/token";
import { usePolling } from "@/lib/usePolling";
import { useFollow } from "@/lib/useFollow";
import { RUNS_ON } from "@/lib/runsOn";
import { RichMessageText } from "@/components/AgentSteps";
import { WhyItLoads } from "@/components/WhyItLoads";

// OpenAI content parts, so vision models can receive images.
type ContentPart =
  | { type: "text"; text: string }
  | { type: "image_url"; image_url: { url: string } };

type Message =
  | {
      kind: "chat"; role: "user" | "assistant"; content: string; images?: string[];
      // How many seconds the model has been thinking, which the chat does not show.
      thinking?: number;
      // The answer ended at the token limit.
      cut?: boolean;
    }
  | { kind: "tool"; action: string; ok: boolean; error?: string };

// After so long a thought the chat says that there is another way.
const LONG_THOUGHT = 15;

// Chat with a model. Either one served on a machine (`instanceId`: a running
// server job, or a registered hand-started server), or one that runs on this
// computer or on a server of one's own (`brain`: its ref in /brains).
// Tools mode, on a machine only (default on): the backend runs a guarded action
// loop so the model can browse/read the instance's filesystems and queue jobs —
// replies then arrive turn-at-once. Toggle Tools off for pure token streaming.
// What works on files of this computer is a session of the Workbench.
export function ChatPanel({ instanceId, port, brain }: {
  instanceId?: string;
  port?: number;
  brain?: string;
}) {
  // An instance can serve several models, one per port (Phase 114). null =
  // the backend's default, its first endpoint. Without a way to name
  // another, a server that was still loading hid a ready model on the same
  // box, and only the first-listed model could ever be chatted with here.
  const [pickedPort, setPickedPort] = useState<number | null>(port ?? null);
  const load = useCallback(async (): Promise<
    ModelStatus & { at?: Brain; runner?: ManagedLocalRunner }
  > => {
    if (!instanceId) {
      const at = (await api.brains()).find((b) => b.ref === brain);
      const runner =
        at && !at.ready
          ? (await api.localRunners()).runners.find((r) => r.brain_ref === brain)
          : undefined;
      return { serving: !!at, ready: !!at?.ready, model_id: at?.model, at, runner };
    }
    const status = await api.modelStatus(instanceId, pickedPort ?? undefined);
    if (pickedPort == null || status.serving) return status;
    // The picked server stopped. Go back to the default instead of showing
    // "no model" while another one may still be serving.
    setPickedPort(null);
    return api.modelStatus(instanceId);
  }, [instanceId, pickedPort, brain]);
  const { data: model, error: statusError, refresh } = usePolling(load, 5000);
  const endpoints = model?.endpoints ?? [];
  const where = model?.at ? RUNS_ON[model.at.kind] : "this machine";

  // A new choice is asked about now, not at the next 5s tick.
  useEffect(() => {
    if (pickedPort != null) refresh();
  }, [pickedPort, refresh]);

  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [images, setImages] = useState<string[]>([]); // pending data-URLs
  const [tools, setTools] = useState(true);
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState("");
  const { box, onScroll, follow } = useFollow();
  const abortRef = useRef<AbortController | null>(null);
  const fileRef = useRef<HTMLInputElement>(null);

  useEffect(() => () => abortRef.current?.abort(), []);

  function addImageFiles(files: FileList | File[]) {
    for (const f of Array.from(files)) {
      if (!f.type.startsWith("image/")) continue;
      const reader = new FileReader();
      reader.onload = () =>
        setImages((prev) => [...prev, String(reader.result)]);
      reader.readAsDataURL(f);
    }
  }

  // History for the API: tool lines are display-only; images become
  // OpenAI content parts (only vision models can actually read them).
  function apiHistory(all: Message[]) {
    return all
      .filter((m): m is Extract<Message, { kind: "chat" }> => m.kind === "chat")
      .map((m) => {
        if (m.role === "user" && m.images?.length) {
          const parts: ContentPart[] = [
            { type: "text", text: m.content },
            ...m.images.map((url) => ({
              type: "image_url" as const,
              image_url: { url },
            })),
          ];
          return { role: m.role, content: parts };
        }
        return { role: m.role, content: m.content };
      });
  }

  async function send(e: React.FormEvent) {
    e.preventDefault();
    const content = input.trim();
    if ((!content && images.length === 0) || streaming) return;
    setInput("");
    setError("");
    const sent: Message = {
      kind: "chat", role: "user", content, images: images.slice(),
    };
    setImages([]);
    const history: Message[] = [...messages, sent];
    setMessages([...history, { kind: "chat", role: "assistant", content: "" }]);
    setStreaming(true);
    follow();

    const abort = new AbortController();
    abortRef.current = abort;
    const began = Date.now();
    try {
      // Raw fetch (request() cannot stream SSE), so the auth header rides
      // here explicitly like every other escape from request().
      const resp = await fetch(
        API_BASE + (instanceId ? `/instances/${instanceId}/chat` : "/v1/chat/completions"),
        {
          method: "POST",
          headers: { "content-type": "application/json", ...authHeaders() },
          // port: the model this panel is showing. Named so the message goes
          // to the model in the header, not to whichever endpoint is first
          // on the instance by the time the request lands.
          body: JSON.stringify({
            messages: apiHistory(history),
            ...(instanceId
              ? { tools, ...(model?.port != null ? { port: model.port } : {}) }
              : { model: brain, stream: true, max_tokens: 8192 }),
          }),
          signal: abort.signal,
        },
      );
      if (!resp.ok || !resp.body) {
        const body = await resp.json().catch(() => ({}));
        throw new Error(body.detail ?? body.error?.message ?? `HTTP ${resp.status}`);
      }
      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        // SSE events are separated by blank lines; keep the tail partial.
        const events = buffer.split("\n\n");
        buffer = events.pop() ?? "";
        for (const event of events) {
          const data = event
            .split("\n")
            .filter((l) => l.startsWith("data: "))
            .map((l) => l.slice(6))
            .join("");
          if (!data || data === "[DONE]") continue;
          try {
            const chunk = JSON.parse(data);
            if (chunk.error) throw new Error(chunk.error.message ?? chunk.error);
            if (chunk.tool) {
              // A guarded tool call ran on the backend: show it inline,
              // keeping the pending assistant bubble last.
              setMessages((m) => [
                ...m.slice(0, -1),
                {
                  kind: "tool",
                  action: chunk.tool.action,
                  ok: chunk.tool.ok,
                  error: chunk.tool.error ?? undefined,
                },
                m[m.length - 1],
              ]);
              continue;
            }
            const choice = chunk.choices?.[0];
            const delta: string = choice?.delta?.content ?? "";
            const thinking = Boolean(
              choice?.delta?.reasoning_content || choice?.delta?.reasoning,
            );
            const cut = choice?.finish_reason === "length";
            if (delta || thinking || cut) {
              setMessages((m) => {
                const out = [...m];
                const last = out[out.length - 1];
                if (last.kind === "chat") {
                  out[out.length - 1] = {
                    ...last,
                    content: last.content + delta,
                    thinking: thinking
                      ? Math.round((Date.now() - began) / 1000)
                      : last.thinking,
                    cut: cut || last.cut,
                  };
                }
                return out;
              });
            }
          } catch (err) {
            if (err instanceof Error && !(err instanceof SyntaxError)) {
              throw err;
            }
            // Ignore unparseable keep-alive lines.
          }
        }
      }
    } catch (err) {
      if (!(err instanceof DOMException && err.name === "AbortError")) {
        setError(err instanceof Error ? err.message : String(err));
      }
    } finally {
      setStreaming(false);
      abortRef.current = null;
    }
  }

  // Manifold started it, so it can be started in another way.
  const ownRunner = /^local:(mlx|llamacpp)-lr_/.test(brain ?? "");

  // Only when there is a choice to make. Rendered above the loading state
  // as well as the chat: the case it exists for is a loading model in
  // front of a ready one.
  const picker =
    endpoints.length > 1 ? (
      <label className="mt-3 flex items-center gap-2 text-xs text-zinc-500">
        Model
        <select
          value={model?.port ?? ""}
          onChange={(e) => setPickedPort(Number(e.target.value))}
          disabled={streaming}
          className="rounded border border-zinc-300 bg-white px-2 py-1 font-mono text-xs text-zinc-700"
        >
          {endpoints.map((e) => (
            <option key={e.port} value={e.port}>
              {e.model_id} (port {e.port})
            </option>
          ))}
        </select>
      </label>
    ) : null;

  if (!model) {
    return (
      <div className="mt-3 rounded border border-zinc-100 bg-zinc-50 p-4 text-sm text-zinc-500">
        {statusError
          ? `Nobody can tell whether a model runs here: ${statusError}`
          : "Looking for a model on this machine..."}
      </div>
    );
  }
  // A program that is busy with the answer may not say that it is there.
  if (!model.serving && !streaming) {
    return (
      <div className="mt-3 rounded border border-zinc-100 bg-zinc-50 p-4 text-sm text-zinc-500">
        {instanceId
          ? "No model runs on this machine yet. Start one on the "
          : "This model does not run now. Start it on the "}
        <Link href="/models" className="font-medium text-teal-600 hover:underline">
          Models page
        </Link>
        .{" "}
        {instanceId
          ? "The chat opens here when it is ready. The first start of a model downloads it; later ones are much faster."
          : "The chat goes on here when it is ready."}
      </div>
    );
  }

  if (!model.ready && !streaming) {
    return (
      <>
      {picker}
      <div className="mt-3 flex items-start gap-3 rounded border border-amber-200 bg-amber-50 p-4 text-sm text-amber-900">
        <span className="mt-1.5 h-2 w-2 shrink-0 animate-pulse rounded-full bg-amber-500" />
        <span>
          <span className="font-mono">{model.model_id}</span> is starting on{" "}
          {where}.{" "}
          {instanceId ? (
            <>
              At its first start it is downloaded, about 15 GB for a model with 7
              billion parameters, which can take several minutes. The chat opens
              here when it is ready. How far it is stands in the{" "}
              <span className="font-medium">Logs</span> of its job on the Jobs page.
            </>
          ) : (
            <>
              The chat opens here when it is ready.
              {model.runner && (
                <span className="mt-1 block">
                  <WhyItLoads runner={model.runner} />
                </span>
              )}
            </>
          )}
          {model.status_detail ? (
            <span className="mt-1 block text-xs text-amber-700">
              It does not answer yet, which is normal while it starts (
              {model.status_detail}).
            </span>
          ) : null}
        </span>
      </div>
      </>
    );
  }

  return (
    <>
    {picker}
    {/* As high as the dock's pane, so that the newest answer and the field
        to write in are both in view. The dock's handle makes it larger. */}
    <div className="mt-3 flex min-h-48 flex-1 flex-col overflow-hidden rounded border border-zinc-200">
      <div className="flex items-center justify-between border-b border-zinc-200 bg-zinc-50 px-3 py-1.5">
        <span className="text-xs text-zinc-500">
          Chatting with{" "}
          <span className="font-mono text-zinc-700">{model.model_id ?? "the model"}</span>{" "}
          on {where}
        </span>
        <span className="flex items-center gap-3">
          {model.model_id && (
            <Link
              href={`/workbench?model=${encodeURIComponent(brain ?? model.model_id)}`}
              className="rounded border border-teal-200 bg-teal-50 px-2 py-0.5 text-[11px] font-medium text-teal-700 hover:bg-teal-100"
              title="Start an agent session with this model"
            >
              Open in Workbench →
            </Link>
          )}
          {instanceId && (
            <label
              className="flex cursor-pointer items-center gap-1 text-xs text-zinc-500"
              title="The model may list and read files on this machine's filesystems and queue jobs. Without it you only talk, and the answer appears word by word."
            >
              <input
                type="checkbox"
                checked={tools}
                onChange={(e) => setTools(e.target.checked)}
              />
              Tools
            </label>
          )}
          {streaming && (
            <button
              onClick={() => abortRef.current?.abort()}
              className="rounded border border-zinc-300 px-2 py-0.5 text-xs hover:bg-zinc-100"
            >
              Stop
            </button>
          )}
        </span>
      </div>

      {model.advice && (
        <p className="border-b border-amber-200 bg-amber-50 px-3 py-1.5 text-xs text-amber-800">
          {model.advice}
        </p>
      )}

      <div
        ref={box}
        onScroll={onScroll}
        className="min-h-0 flex-1 overflow-y-auto p-3"
        onDragOver={(e) => e.preventDefault()}
        onDrop={(e) => {
          e.preventDefault();
          addImageFiles(e.dataTransfer.files);
        }}
      >
        <div className="space-y-3">
          {messages.length === 0 && (
            <p className="text-sm text-zinc-400">
              {instanceId
                ? "Say something. The answer comes from this machine, and nothing goes to a company\u2019s API. With Tools on, the model can list and read files on the machine\u2019s filesystems and queue jobs."
                : "Say something. Here you only talk. To have the model work on files, open it in the Workbench."}{" "}
              A model that sees pictures takes one that you drag in here.
            </p>
          )}
          {messages.map((m, i) =>
            m.kind === "tool" ? (
              <p key={i} className="text-xs text-zinc-400">
                <span className="font-mono">
                  tool: {m.action} {m.ok ? "ok" : `failed${m.error ? `: ${m.error}` : ""}`}
                </span>
              </p>
            ) : (
              <div
                key={i}
                className={m.role === "user" ? "flex justify-end" : "flex"}
              >
                <div
                  className={
                    m.role === "user"
                      ? "max-w-[80%] rounded-lg bg-zinc-900 px-3 py-2 text-sm text-white"
                      : "min-w-0 max-w-[80%] rounded-lg bg-zinc-100 px-3 py-2 text-sm text-zinc-800"
                  }
                >
                  {m.images?.map((url, j) => (
                    // eslint-disable-next-line @next/next/no-img-element
                    <img
                      key={j}
                      src={url}
                      alt="attached"
                      className="mb-2 max-h-48 rounded"
                    />
                  ))}
                  {(m.role === "assistant" && m.content
                    ? <RichMessageText text={m.content} />
                    : m.content) ||
                    (streaming && i === messages.length - 1
                      ? m.thinking === undefined ? "…" : `Thinking… ${m.thinking} s`
                      : "")}
                  {!m.content && streaming && ownRunner && (m.thinking ?? 0) >= LONG_THOUGHT && (
                    <span className="mt-1 block text-xs text-zinc-500">
                      Many models can answer at once instead. Stop it on the
                      Models page and start it again with &ldquo;Answer at once,
                      without thinking first&rdquo;.
                    </span>
                  )}
                  {m.cut && (
                    <span className="mt-1 block text-xs text-amber-700">
                      {m.content
                        ? "Cut off here: the answer reached its token limit. Ask the model to go on, or for a shorter answer."
                        : "No answer: the model reached its token limit first, usually while it was still thinking. Ask for less at once."}
                    </span>
                  )}
                </div>
              </div>
            ),
          )}
        </div>
      </div>

      {error && (
        <p className="border-t border-red-100 bg-red-50 px-3 py-2 text-xs text-red-700">
          {error}
        </p>
      )}

      {images.length > 0 && (
        <div className="flex items-center gap-2 border-t border-zinc-200 bg-zinc-50 px-3 py-2">
          {images.map((url, i) => (
            // eslint-disable-next-line @next/next/no-img-element
            <img key={i} src={url} alt="pending" className="h-12 rounded" />
          ))}
          <button
            type="button"
            onClick={() => setImages([])}
            className="text-xs text-zinc-500 hover:text-zinc-800"
          >
            Clear
          </button>
          <span className="text-[11px] text-zinc-400">
            Only a model that reads pictures can answer this, for example Qwen3.5
            or Gemma 4.
          </span>
        </div>
      )}

      <form onSubmit={send} className="flex gap-2 border-t border-zinc-200 p-2">
        <input
          ref={fileRef}
          type="file"
          accept="image/*"
          multiple
          className="hidden"
          onChange={(e) => {
            if (e.target.files) addImageFiles(e.target.files);
            e.target.value = "";
          }}
        />
        <button
          type="button"
          onClick={() => fileRef.current?.click()}
          title="Send a picture, to a model that sees pictures"
          className="rounded border border-zinc-300 px-2.5 py-1.5 text-sm text-zinc-600 hover:bg-zinc-50"
        >
          Picture
        </button>
        <input
          className="flex-1 rounded border border-zinc-300 px-2.5 py-1.5 text-sm"
          aria-label="Message"
          placeholder={`Message ${model.model_id ?? "the model"}...`}
          value={input}
          onChange={(e) => setInput(e.target.value)}
        />
        <button
          type="submit"
          disabled={streaming || (!input.trim() && images.length === 0)}
          className="rounded bg-zinc-900 px-4 py-1.5 text-sm font-medium text-white hover:bg-zinc-700 disabled:opacity-50"
        >
          Send
        </button>
      </form>
    </div>
    </>
  );
}
