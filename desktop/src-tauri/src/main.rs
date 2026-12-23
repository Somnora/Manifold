// Manifold desktop shell (Tauri v2).
//
// Responsibilities - deliberately tiny, per the thin-client rule:
// 1. Spawn the PyInstaller'd backend (bundle.externalBin sidecar). ALL
//    logic lives there; this window is just chrome around localhost.
// 2. Show the splash until the backend's port answers, then navigate the
//    window to it.
// 3. On quit, ask the backend to stop and wait for it, so nothing it
//    started on this computer keeps running after the app is gone.

#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

use std::net::TcpStream;
use std::path::PathBuf;
use std::sync::mpsc::{channel, Receiver};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use tauri::{Manager, RunEvent};
use tauri_plugin_shell::process::CommandChild;
use tauri_plugin_shell::ShellExt;

const PORT: u16 = 8000;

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

fn port_open(port: u16) -> bool {
    TcpStream::connect_timeout(
        &format!("127.0.0.1:{port}").parse().unwrap(),
        Duration::from_millis(400),
    )
    .is_ok()
}

// The app's data dir, mirroring backend/app/config.py::_default_data_root
// for the packaged (frozen) backend: that is where it keeps its .env, and
// where it GENERATES MANIFOLD_API_TOKEN on first real-mode boot - before
// the port ever answers, so by the time we navigate the token exists.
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
// dev-reuse branch (port 8000 already serving from a repo checkout whose
// .env lives elsewhere) - the dashboard's paste gate covers that case.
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

fn main() {
    tauri::Builder::default()
        .plugin(tauri_plugin_shell::init())
        .setup(|app| {
            // If the port is already serving (a dev backend, or a second
            // app launch), reuse it instead of spawning a duplicate that
            // would fail to bind anyway.
            if !port_open(PORT) {
                // MANIFOLD_PARENT_WATCHDOG: the backend watches its stdin
                // pipe and stops when a byte arrives (on quit, below) or when
                // the pipe closes, which is what it sees if this program
                // crashes or is killed.
                let (mut events, child) = app
                    .shell()
                    .sidecar("manifold-backend")
                    .expect("sidecar binary missing from bundle")
                    .env("MANIFOLD_PORT", PORT.to_string())
                    .env("MANIFOLD_PARENT_WATCHDOG", "1")
                    .spawn()
                    .expect("failed to spawn manifold-backend");
                let (alive, ended) = channel::<()>();
                tauri::async_runtime::spawn(async move {
                    // Its output arrives here too, and has to be taken: a
                    // full channel would block the backend.
                    while events.recv().await.is_some() {}
                    drop(alive);
                });
                app.manage(Running(Mutex::new(Some(Backend { child, ended }))));
            }

            let handle = app.handle().clone();
            std::thread::spawn(move || {
                // Wait up to 60s for the backend to answer, then leave the
                // splash for the real dashboard.
                for _ in 0..150 {
                    if port_open(PORT) {
                        break;
                    }
                    std::thread::sleep(Duration::from_millis(400));
                }
                if let Some(window) = handle.get_webview_window("main") {
                    // Hand the API token to the dashboard as /?token=<v>:
                    // the frontend stores it and scrubs the URL (TokenGate).
                    // The generated token is urlsafe base64, so it needs no
                    // escaping; a hand-edited exotic one that fails to parse
                    // falls back to the bare URL and the paste gate.
                    let bare = format!("http://127.0.0.1:{PORT}");
                    let url = api_token()
                        .and_then(|token| format!("{bare}/?token={token}").parse().ok())
                        .unwrap_or_else(|| bare.parse().unwrap());
                    let _ = window.navigate(url);
                }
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
