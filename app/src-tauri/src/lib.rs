//! OpenLift Studio desktop shell.
//!
//! The shell does three things and nothing else:
//!  1. On first start (or after an update) it builds the worker's private Python runtime with the
//!     bundled `uv`: a managed CPython 3.12 plus a handful of pinned, hash-checked packages
//!     (requirements-core.txt). Everything lives in the per-user data folder.
//!  2. It starts the worker (`python -m openlift_worker serve`) on 127.0.0.1 with a random port
//!     and token, and hands URL + token to the web UI. The worker exits when the shell does
//!     (stdin EOF + parent-pid watch), so no orphan processes are left behind.
//!  3. It reports progress and errors to the UI (`worker_status`, `bootstrap-log` events) and
//!     can restart the worker (`restart_worker`).
//! All heavy lifting (model environments, downloads, jobs) is done by the worker.

use serde::Serialize;
use std::fs::{self, File, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use tauri::{AppHandle, Emitter, Manager, RunEvent};

const APP_ID: &str = "openlift-studio";
const CORE_PYTHON: &str = "3.12";
const READY_TIMEOUT: Duration = Duration::from_secs(180);

#[derive(Clone, Serialize)]
pub struct Status {
    state: &'static str, // starting | installing | ready | error
    message: String,
    url: Option<String>,
    token: Option<String>,
}

#[derive(Default)]
struct Proc {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
    generation: u64,
}

pub struct Worker {
    status: Mutex<Status>,
    proc: Mutex<Proc>,
    log: Mutex<Option<File>>,
}

impl Worker {
    fn new() -> Self {
        Worker {
            status: Mutex::new(Status { state: "starting", message: "Starting…".into(), url: None, token: None }),
            proc: Mutex::new(Proc::default()),
            log: Mutex::new(None),
        }
    }

    fn set(&self, state: &'static str, message: impl Into<String>) {
        let mut s = self.status.lock().unwrap();
        s.state = state;
        s.message = message.into();
        if state != "ready" {
            s.url = None;
            s.token = None;
        }
    }

    fn is_ready(&self) -> bool {
        self.status.lock().unwrap().state == "ready"
    }

    fn generation(&self) -> u64 {
        self.proc.lock().unwrap().generation
    }

    fn log_line(&self, app: &AppHandle, line: &str, emit: bool) {
        if let Some(f) = self.log.lock().unwrap().as_mut() {
            let _ = writeln!(f, "{line}");
        }
        if emit {
            let _ = app.emit("bootstrap-log", line.to_string());
        }
    }

    /// Stop the worker: closing stdin makes it shut down cleanly; kill as a fallback.
    fn stop(&self) {
        let mut p = self.proc.lock().unwrap();
        p.stdin.take();
        if let Some(mut child) = p.child.take() {
            let deadline = Instant::now() + Duration::from_secs(4);
            loop {
                match child.try_wait() {
                    Ok(Some(_)) => break,
                    Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(100)),
                    _ => {
                        let _ = child.kill();
                        let _ = child.wait();
                        break;
                    }
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------- paths
fn home() -> PathBuf {
    #[cfg(windows)]
    let h = std::env::var_os("USERPROFILE");
    #[cfg(not(windows))]
    let h = std::env::var_os("HOME");
    h.map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."))
}

/// Same rules as `openlift_worker.paths.default_data_dir()`.
fn data_dir() -> PathBuf {
    if let Some(d) = std::env::var_os("OPENLIFT_DATA_DIR").filter(|v| !v.is_empty()) {
        let s = d.to_string_lossy().to_string();
        if let Some(rest) = s.strip_prefix("~/").or_else(|| s.strip_prefix("~\\")) {
            return home().join(rest);
        }
        return PathBuf::from(d);
    }
    platform_data_base().join(APP_ID)
}

#[cfg(windows)]
fn platform_data_base() -> PathBuf {
    std::env::var_os("LOCALAPPDATA")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join("AppData").join("Local"))
}

#[cfg(target_os = "macos")]
fn platform_data_base() -> PathBuf {
    home().join("Library").join("Application Support")
}

#[cfg(all(unix, not(target_os = "macos")))]
fn platform_data_base() -> PathBuf {
    std::env::var_os("XDG_DATA_HOME")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| home().join(".local").join("share"))
}

fn venv_python(env: &Path) -> PathBuf {
    if cfg!(windows) {
        env.join("Scripts").join("python.exe")
    } else {
        env.join("bin").join("python")
    }
}

/// The bundled uv sits next to the app executable as `openlift-uv` (Tauri `externalBin`; the name
/// avoids clashing with a system uv in /usr/bin). OPENLIFT_UV overrides.
fn uv_path() -> Result<PathBuf, String> {
    if let Some(p) = std::env::var_os("OPENLIFT_UV").filter(|v| !v.is_empty()) {
        return Ok(PathBuf::from(p));
    }
    let exe = std::env::current_exe().map_err(|e| format!("cannot locate the app executable: {e}"))?;
    let dir = exe.parent().ok_or("cannot locate the app folder")?;
    let name = if cfg!(windows) { "openlift-uv.exe" } else { "openlift-uv" };
    let p = dir.join(name);
    if p.exists() {
        Ok(p)
    } else {
        Err(format!("The bundled package manager is missing ({}). Please reinstall OpenLift Studio.", p.display()))
    }
}

fn hide_console(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

fn uv_command(uv: &Path, data: &Path) -> Command {
    let mut cmd = Command::new(uv);
    cmd.env("UV_CACHE_DIR", data.join("cache").join("uv"))
        .env("UV_PYTHON_INSTALL_DIR", data.join("python"))
        .env("UV_PYTHON_PREFERENCE", "only-managed")
        .env("UV_NO_PROGRESS", "1")
        .env("UV_HTTP_TIMEOUT", "900")
        .env_remove("VIRTUAL_ENV")
        .env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH");
    hide_console(&mut cmd);
    cmd
}

/// Optional PyPI mirror from the user's settings (same file the worker uses).
fn pypi_mirror(data: &Path) -> Option<String> {
    let text = fs::read_to_string(data.join("settings.json")).ok()?;
    let v: serde_json::Value = serde_json::from_str(&text).ok()?;
    let url = v.get("pypi_index_url")?.as_str()?.trim().trim_end_matches('/').to_string();
    (!url.is_empty()).then_some(url)
}

/// Run a command, streaming its output to the log and the boot screen.
fn run_logged(app: &AppHandle, w: &Worker, mut cmd: Command, what: &str) -> Result<(), String> {
    w.log_line(app, &format!("$ {what}"), true);
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped()).stdin(Stdio::null());
    let mut child = cmd.spawn().map_err(|e| format!("{what}: could not start ({e})"))?;
    let out = child.stdout.take().unwrap();
    let err = child.stderr.take().unwrap();
    let (app2, w2): (AppHandle, &Worker) = (app.clone(), w);
    thread::scope(|s| {
        s.spawn(|| {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                w2.log_line(&app2, &line, true);
            }
        });
        for line in BufReader::new(out).lines().map_while(Result::ok) {
            w.log_line(app, &line, true);
        }
    });
    let status = child.wait().map_err(|e| e.to_string())?;
    if status.success() {
        Ok(())
    } else {
        Err(format!("{what} failed ({status}). Check your internet connection and the log in {}.",
            data_dir().join("logs").join("shell.log").display()))
    }
}

// ---------------------------------------------------------------------------- bootstrap
fn bootstrap(app: AppHandle, w: Arc<Worker>, generation: u64) {
    if let Err(e) = try_bootstrap(&app, &w, generation) {
        if w.generation() == generation {
            w.log_line(&app, &format!("ERROR: {e}"), true);
            w.set("error", e);
        }
    }
}

fn try_bootstrap(app: &AppHandle, w: &Arc<Worker>, generation: u64) -> Result<(), String> {
    let res = app.path().resource_dir().map_err(|e| format!("cannot locate app resources: {e}"))?;
    let worker_dir = res.join("worker");
    let adapters = res.join("adapters");
    let requirements = worker_dir.join("requirements-core.txt");
    for p in [&worker_dir.join("openlift_worker"), &adapters, &requirements] {
        if !p.exists() {
            return Err(format!("The installation is incomplete ({} is missing). Please reinstall OpenLift Studio.", p.display()));
        }
    }
    let data = data_dir();
    fs::create_dir_all(data.join("logs")).map_err(|e| format!("cannot create {}: {e}", data.display()))?;
    *w.log.lock().unwrap() = OpenOptions::new().create(true).append(true).open(data.join("logs").join("shell.log")).ok();
    let uv = uv_path()?;

    // 1. private worker runtime (first start, or when the pinned requirements change)
    let env = data.join("envs").join("core");
    let py = venv_python(&env);
    let req_text = fs::read_to_string(&requirements).map_err(|e| e.to_string())?;
    let want = format!("{}\n{}", env!("CARGO_PKG_VERSION"), req_text);
    let stamp = env.join(".openlift-core-stamp");
    if !py.exists() || fs::read_to_string(&stamp).unwrap_or_default() != want {
        w.set("installing", "Setting up the worker runtime (first start only, about a minute)…");
        if !py.exists() {
            if env.exists() {
                let _ = fs::remove_dir_all(&env); // half-created by an interrupted first start
            }
            let mut cmd = uv_command(&uv, &data);
            cmd.args(["venv", "--python", CORE_PYTHON, "--no-config"]).arg(&env);
            run_logged(app, w, cmd, &format!("uv venv --python {CORE_PYTHON}"))?;
        }
        let mut cmd = uv_command(&uv, &data);
        cmd.args(["pip", "sync", "--no-config", "--python"]).arg(&py).arg(&requirements);
        if let Some(mirror) = pypi_mirror(&data) {
            cmd.args(["--index-url", &mirror]);
        }
        run_logged(app, w, cmd, "uv pip sync requirements-core.txt")?;
        fs::write(&stamp, &want).map_err(|e| e.to_string())?;
    }
    if w.generation() != generation {
        return Ok(()); // restarted meanwhile
    }

    // 2. start the worker
    w.set("starting", "Starting the worker…");
    let mut cmd = Command::new(&py);
    cmd.args(["-I", "-c", "import sys; sys.path.insert(0, sys.argv.pop(1)); from openlift_worker.__main__ import main; sys.exit(main())"])
        .arg(&worker_dir)
        .arg("--data-dir").arg(&data)
        .arg("--adapters-dir").arg(&adapters)
        .arg("--uv").arg(&uv)
        .args(["serve", "--port", "0", "--exit-on-stdin-eof", "--parent-pid"])
        .arg(std::process::id().to_string())
        .env("PYTHONUNBUFFERED", "1")
        .env("PYTHONIOENCODING", "utf-8")
        .env("OPENLIFT_UV", &uv)
        .env_remove("PYTHONHOME")
        .env_remove("PYTHONPATH")
        .env_remove("VIRTUAL_ENV")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    hide_console(&mut cmd);
    w.log_line(app, "$ openlift_worker serve", false);
    let mut child = cmd.spawn().map_err(|e| format!("could not start the worker: {e}"))?;
    let stdout = child.stdout.take().unwrap();
    let stderr = child.stderr.take().unwrap();
    {
        let mut p = w.proc.lock().unwrap();
        if p.generation != generation {
            let _ = child.kill();
            return Ok(());
        }
        p.stdin = child.stdin.take();
        p.child = Some(child);
    }

    // stdout: the READY line, then plain log lines
    {
        let (app, w) = (app.clone(), w.clone());
        thread::spawn(move || {
            for line in BufReader::new(stdout).lines().map_while(Result::ok) {
                if let Some(json) = line.strip_prefix("OPENLIFT_READY ") {
                    match serde_json::from_str::<serde_json::Value>(json) {
                        Ok(v) if w.generation() == generation => {
                            let mut s = w.status.lock().unwrap();
                            s.state = "ready";
                            s.message = "Worker ready".into();
                            s.url = v["url"].as_str().map(String::from);
                            s.token = v["token"].as_str().map(String::from);
                        }
                        _ => {}
                    }
                    w.log_line(&app, "worker ready", false);
                } else {
                    let ready = w.is_ready();
                    w.log_line(&app, &line, !ready);
                }
            }
        });
    }
    {
        let (app, w) = (app.clone(), w.clone());
        thread::spawn(move || {
            for line in BufReader::new(stderr).lines().map_while(Result::ok) {
                let ready = w.is_ready();
                w.log_line(&app, &line, !ready);
            }
        });
    }
    // watchdog: report an unexpected exit or a worker that never becomes ready
    {
        let (w, started) = (w.clone(), Instant::now());
        thread::spawn(move || loop {
            thread::sleep(Duration::from_millis(500));
            let mut p = w.proc.lock().unwrap();
            if p.generation != generation {
                return;
            }
            let exited = match p.child.as_mut() {
                Some(c) => c.try_wait().ok().flatten(),
                None => return,
            };
            if let Some(code) = exited {
                p.child = None;
                p.stdin = None;
                drop(p);
                w.set("error", format!("The worker stopped unexpectedly ({code}). Details are in {}.",
                    data_dir().join("logs").join("shell.log").display()));
                return;
            }
            drop(p);
            if !w.is_ready() && started.elapsed() > READY_TIMEOUT {
                w.stop();
                w.set("error", "The worker did not start within 3 minutes. Try Retry; details are in the log.");
                return;
            }
        });
    }
    Ok(())
}

fn start(app: AppHandle, w: Arc<Worker>) {
    w.stop();
    let generation = {
        let mut p = w.proc.lock().unwrap();
        p.generation += 1;
        p.generation
    };
    w.set("starting", "Starting…");
    thread::spawn(move || bootstrap(app, w, generation));
}

// ---------------------------------------------------------------------------- commands
#[tauri::command]
fn worker_status(w: tauri::State<'_, Arc<Worker>>) -> Status {
    w.status.lock().unwrap().clone()
}

#[tauri::command]
fn restart_worker(app: AppHandle, w: tauri::State<'_, Arc<Worker>>) {
    start(app, w.inner().clone());
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // WebKitGTK's DMA-BUF renderer shows a blank window on many NVIDIA setups; the shared-memory
    // path is reliable and WebGL stays hardware-accelerated.
    #[cfg(target_os = "linux")]
    if std::env::var_os("WEBKIT_DISABLE_DMABUF_RENDERER").is_none() && Path::new("/proc/driver/nvidia/version").exists() {
        std::env::set_var("WEBKIT_DISABLE_DMABUF_RENDERER", "1");
    }

    let worker = Arc::new(Worker::new());
    let for_setup = worker.clone();
    tauri::Builder::default()
        .plugin(tauri_plugin_single_instance::init(|app, _args, _cwd| {
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.unminimize();
                let _ = win.set_focus();
            }
        }))
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_opener::init())
        .manage(worker)
        .invoke_handler(tauri::generate_handler![worker_status, restart_worker])
        .setup(move |app| {
            start(app.handle().clone(), for_setup.clone());
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while starting OpenLift Studio")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                if let Some(w) = app.try_state::<Arc<Worker>>() {
                    w.stop();
                }
            }
        });
}
