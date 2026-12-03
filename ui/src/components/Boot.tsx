import { useEffect, useRef, useState } from "preact/hooks";
import { isTauri, setConn } from "../api";
import { Icon } from "./Icon";

interface BootStatus {
  state: "starting" | "installing" | "ready" | "error";
  message: string;
  url?: string;
  token?: string;
}

/** First-run / startup screen. In the desktop app the Rust shell prepares the worker runtime
 *  (Python + a few packages via the bundled uv, once) and reports progress here. */
export function Boot({ error, onReady }: { error: string | null; onReady: () => void }) {
  const [status, setStatus] = useState<BootStatus>({ state: "starting", message: "Starting the worker…" });
  const [lines, setLines] = useState<string[]>([]);
  const logRef = useRef<HTMLPreElement>(null);

  useEffect(() => {
    if (!isTauri()) return;
    let unlisten: (() => void) | undefined;
    let done = false;
    (async () => {
      const { invoke } = await import("@tauri-apps/api/core");
      const { listen } = await import("@tauri-apps/api/event");
      unlisten = await listen<string>("bootstrap-log", (e) => setLines((l) => [...l.slice(-400), e.payload]));
      const poll = async () => {
        while (!done) {
          const s = (await invoke("worker_status")) as BootStatus;
          setStatus(s);
          if (s.state === "ready" && s.url && s.token) {
            done = true;
            setConn({ base: s.url, token: s.token, tauri: true });
            onReady();
            return;
          }
          if (s.state === "error") return;
          await new Promise((r) => setTimeout(r, 500));
        }
      };
      poll();
    })();
    return () => {
      done = true;
      unlisten?.();
    };
  }, []);

  useEffect(() => {
    logRef.current?.scrollTo(0, logRef.current.scrollHeight);
  }, [lines]);

  const failed = error || status.state === "error";
  return (
    <div class="boot">
      <div class="card">
        <div class="card-head">
          <img src="./icon.svg" width={28} height={28} alt="" />
          <h1>OpenLift Studio</h1>
          <span class="right">
            {failed ? <span class="badge err">error</span> : <span class="spin" />}
          </span>
        </div>
        <div class="card-body col">
          {failed ? (
            <div class="callout err">{error || status.message}</div>
          ) : (
            <div class="row"><Icon name="info" /> {status.message}</div>
          )}
          {status.state === "installing" && (
            <div class="muted small">
              First start: setting up the worker's private Python runtime (about 60 MB, once). Model environments and
              weights are downloaded later, only for the tools you choose in Models.
            </div>
          )}
          {lines.length > 0 && <pre class="log" ref={logRef}>{lines.join("\n")}</pre>}
          {failed && isTauri() && (
            <div class="row">
              <button class="btn" onClick={async () => {
                const { invoke } = await import("@tauri-apps/api/core");
                await invoke("restart_worker");
                window.location.reload();
              }}><Icon name="refresh" /> Retry</button>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
