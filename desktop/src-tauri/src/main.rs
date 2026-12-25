// Manifold desktop shell (Tauri v2).
//
// Responsibilities - deliberately tiny, per the thin-client rule:
// 1. Spawn the PyInstaller'd backend (bundle.externalBin sidecar). ALL
//    logic lives there; this window is just chrome around localhost.
// 2. Show the splash until the backend says where it answers, then navigate
//    the window there. Never to an address that it did not name: another
//    program may have the usual port, and the address carries our token.
// 3. On quit, ask the backend to stop and wait for it, so nothing it
//    started on this computer keeps running after the app is gone.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tauri::{Manager, RunEvent};
use tauri_plugin_shell::process::{CommandChild, CommandEvent};
use tauri_plugin_shell::ShellExt;

// How long a quit waits before it ends the backend by force. The backend
// gives itself less (STOP_SECONDS in backend/desktop.py), so this is reached
// only when it cannot act at all.
const STOP_WAIT: Duration = Duration::from_secs(100);

struct Backend {
    child: CommandChild,
    // Nothing is sent on it: it closes when the backend has ended.
    ended: Receiver<()>,
}

struct Running(Mutex<Option<Backend>>);

// Cmd-Q leaves the window up until this program ends, and that can take a
// while. macOS takes a hidden window away at the end of a turn of its event
// loop, but a quit runs inside the last turn, so this adds some. It keeps
// going for a moment because AppKit cuts most of them short.
fn hide_windows(app: &tauri::AppHandle) {
    for window in app.webview_windows().values() {
        let _ = window.hide();
    }
    #[cfg(target_os = "macos")]
    {
        use std::ffi::c_void;
        #[link(name = "CoreFoundation", kind = "framework")]
        extern "C" {
            static kCFRunLoopDefaultMode: *const c_void;
            fn CFRunLoopRunInMode(mode: *const c_void, seconds: f64, one_source: u8) -> i32;
        }
        let start = Instant::now();
        while start.elapsed() < Duration::from_millis(100) {
            unsafe { CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0.05, 0) };
        }
    }
}

// What the backend prints once it answers, or once it has found out that
// another one does (main() in backend/desktop.py).
fn address_in(line: &str) -> Option<String> {
    ["manifold: serving on ", "manifold: already serving on "]
        .iter()
        .find_map(|start| line.strip_prefix(start))
        .map(|address| address.trim().to_string())
}

// The app's data dir, mirroring backend/app/config.py::_default_data_root
// for the packaged (frozen) backend: that is where it keeps its .env, and
// where it GENERATES MANIFOLD_API_TOKEN on first real-mode boot - before
// it answers, so by the time we navigate the token exists.
fn data_env_path() -> Option<PathBuf> {
    if let Ok(dir) = std::env::var("MANIFOLD_DATA_DIR") {
        return Some(PathBuf::from(dir).join(".env"));
    }
    let dir = if cfg!(target_os = "macos") {
        std::env::var_os("HOME").map(|home| {
            PathBuf::from(home)
                .join("Library")
                .join("Application Support")
                .join("Manifold")
        })
    } else if cfg!(target_os = "windows") {
        std::env::var_os("APPDATA").map(|appdata| PathBuf::from(appdata).join("Manifold"))
    } else {
        std::env::var_os("HOME")
            .map(|home| PathBuf::from(home).join(".local").join("share").join("manifold"))
    };
    dir.map(|d| d.join(".env"))
}

// MANIFOLD_API_TOKEN from the data-dir .env, if both exist. None on the
// dev-reuse branch (a repo checkout serves on port 8000, and its .env lives
// elsewhere) - the dashboard's paste gate covers that case.
fn api_token() -> Option<String> {
    let text = std::fs::read_to_string(data_env_path()?).ok()?;
    // A byte-order mark (an editor's "UTF-8 with BOM") is not part of the
    // first key's name, as the backend reads it (utf-8-sig).
    let text = text.strip_prefix('\u{feff}').unwrap_or(&text);
    // The LAST matching line wins, as dotenv (the backend's reader) does.
    let mut found = None;
    // Lines end at \n, \r\n or a lone \r, as dotenv splits them (a
    // CR-only .env would otherwise read as one line, and the "token"
    // handed to the dashboard would be the rest of the file).
    for line in text.split(|c| c == '\n' || c == '\r') {
        let line = line.trim();
        if line.starts_with('#') {
            continue;
        }
        if let Some((key, value)) = line.split_once('=') {
            if key.trim() == "MANIFOLD_API_TOKEN" && !value.trim().is_empty() {
                found = Some(value.trim().to_string());
            }
        }
    }
    found
}

// Leave the splash for the dashboard.
fn open(app: &tauri::AppHandle, address: &str) {
    if let Some(window) = app.get_webview_window("main") {
        // Hand the API token to the dashboard as /?token=<v>: the frontend
        // stores it and scrubs the URL (TokenGate). The generated token is
        // urlsafe base64, so it needs no escaping; a hand-edited exotic one
        // that fails to parse falls back to the bare URL and the paste gate.
        let url = api_token()
            .and_then(|token| format!("{address}/?token={token}").parse().ok())
            .or_else(|| address.parse().ok());
        if let Some(url) = url {
            let _ = window.navigate(url);
        }
    }
}

// The backend ended before it answered. The splash used to say "starting" for
// a minute, and then the window was empty.
fn say_why(app: &tauri::AppHandle, said: &str) {
    let said = said.trim_start_matches("manifold: ");
    if let (Some(window), Ok(text)) = (
        app.get_webview_window("main"),
        serde_json::to_string(&format!("Manifold could not start. {said}")),
    ) {
        let _ = window.eval(format!(
            "document.querySelector('.sub').textContent = {text}"
        ));
    }
}

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .setup(|app| {
            // MANIFOLD_PARENT_WATCHDOG: the backend watches its stdin pipe
            // and stops when a byte arrives (on quit, below) or when the pipe
            // closes, which is what it sees if this program crashes or is
            // killed. It picks its own port, and ends at once when Manifold
            // runs already (the app opened twice, or a dev backend).
            let (mut events, child) = app
                .shell()
                .sidecar("manifold-backend")
                .expect("sidecar binary missing from bundle")
                .env("MANIFOLD_PARENT_WATCHDOG", "1")
                .spawn()
                .expect("failed to spawn manifold-backend");
            let (alive, ended) = channel::<()>();
            app.manage(Running(Mutex::new(Some(Backend { child, ended }))));

            let handle = app.handle().clone();
            tauri::async_runtime::spawn(async move {
                // Its output has to be taken to the end: a full channel would
                // block the backend.
                let mut opened = false;
                let mut said = String::new();
                while let Some(event) = events.recv().await {
                    match event {
                        CommandEvent::Stdout(line) if !opened => {
                            let line = String::from_utf8_lossy(&line);
                            if let Some(address) = address_in(line.trim()) {
                                open(&handle, &address);
                                opened = true;
                            }
                        }
                        CommandEvent::Stderr(line) if !opened => {
                            let line = String::from_utf8_lossy(&line);
                            // Its own reason, which may take several lines, or
                            // else the last thing it said.
                            if !said.starts_with("manifold:") {
                                if !line.trim().is_empty() {
                                    said = line.trim().to_string();
                                }
                            } else if said.len() < 500 {
                                said = format!("{said} {}", line.trim());
                            }
                        }
                        _ => {}
                    }
                }
                if !opened {
                    say_why(&handle, &said);
                }
                drop(alive);
            });
            Ok(())
        })
        .build(tauri::generate_context!())
        .expect("error while building manifold")
        .run(|app, event| {
            if let RunEvent::Exit = event {
                // Instances in the cloud keep running (that is backend
                // policy), but nothing on this computer outlives its window.
                let backend = app
                    .try_state::<Running>()
                    .and_then(|running| running.0.lock().unwrap().take());
                if let Some(mut backend) = backend {
                    // Ask first. kill() alone ends the backend on the spot,
                    // and then the model servers and commands it started run
                    // on, and its log says it died.
                    let _ = backend.child.write(b"q");
                    hide_windows(app);
                    let _ = backend.ended.recv_timeout(STOP_WAIT);
                    // Does nothing to a process that has already ended.
                    let _ = backend.child.kill();
                }
            }
        });
}
