# Desktop builds: .dmg and .msi

Manifold ships as a native desktop app: a Tauri window around the whole
product, with its backend frozen into one program. Users double-click Manifold.app; nothing
else to install.

```
Manifold.app / Manifold.msi
  [ Tauri shell (~7MB) - native window, spawns and reaps the backend ]
        |
  [ manifold-backend (PyInstaller ONEDIR, ~120MB unpacked) - the entire
      product: FastAPI backend + templates/ + sidecar + the dashboard
      baked in, serving http://127.0.0.1:8000 on loopback only ]
```

The backend is a PyInstaller **onedir** tree (the binary next to its
`_internal/` libraries), not a single-file executable: onefile
re-extracts ~87MB on every spawn and macOS re-assesses each fresh
extraction, which put multi-second tails on MCP client handshakes and
leaked temp dirs on every non-graceful exit (numbers in DECISIONS.md,
phases 106/109). The per-platform layout lives in
`scripts/stage-sidecar.sh`:

- **macOS**: the tree ships at `Contents/Resources/backend/`; a small C
  shim (`scripts/backend-shim.c`) stands at the historical sidecar path
  `Contents/MacOS/manifold-backend` and exec()s the real binary, so
  every existing MCP client registration keeps working unchanged.
- **Windows**: the real exe is the sidecar and `_internal/` ships as a
  resource into the install root beside it - adjacency without a shim.

## How the pieces map

| Dev world | Packaged world |
| --- | --- |
| `uv run uvicorn ...` on :8000 | `manifold-backend` sidecar on :8000 |
| `npm run dev` on :3000 | static export baked into the binary, served at `/` |
| repo `.env` / `config.yaml` / `manifold.db` | per-user data dir (below) |
| `templates/`, `sidecar/` in the repo | bundled read-only inside the binary |

- **RESOURCE_ROOT vs DATA_ROOT** (`backend/app/config.py`): read-only
  assets ship inside the bundle; all mutable state (secrets, tunables,
  database, host-key pins) lives in the platform data dir -
  `~/Library/Application Support/Manifold` on macOS, `%APPDATA%\Manifold`
  on Windows. First run scaffolds it and seeds `config.yaml` from the
  bundled default. Development is untouched (both roots = repo root).
- The dashboard detects where it is served from (`dashboard/lib/backend.ts`):
  same-origin when the backend serves it, `localhost:8000` when running
  under `npm run dev`. `NEXT_PUBLIC_API_URL` still overrides both.
- The shell is dumb on purpose: spawn sidecar, wait for the port, navigate,
  kill on exit. Every rule stays in the backend (thin-client rule).

## Which Python, and which macOS

The app ships with the Python named in `backend/.python-version`, in uv's own
build of it, on every platform. Homebrew's builds are made for the macOS of the
machine they are on, and an app built with one may not start on an older macOS
although `Info.plist` promises it. After a build, this compares every program
in the app with that promise (the release build does it too):

```bash
./scripts/check-mac-version.sh /Applications/Manifold.app
```

The app promises macOS 13.3. Its programs would run on macOS 12, but its window
draws the dashboard with the WebKit that comes with macOS, and the pages need
the one of Safari 16.4, which came with 13.3. A newer Safari on an older macOS
does not change what the window uses.

On an Intel Mac, `build-backend.sh` also builds OpenSSL (some minutes)
and compiles `cryptography` with it, because that package has no ready-made
build for Intel Macs any more. `scripts/build-openssl.sh` names the version.

## Building locally (macOS)

```bash
./scripts/build-backend.sh          # dashboard export + PyInstaller freeze (onedir)
./scripts/stage-sidecar.sh          # compile the shim, stage tree + sidecar
cd desktop
npm install
npx tauri build --bundles dmg       # -> src-tauri/target/release/bundle/dmg/
```

Requirements: Node 20.9+, uv, Rust (`brew install rustup && rustup default
stable`). The first Tauri build compiles the Rust world (several minutes);
afterwards it is incremental.

Quick smoke test without the shell: `backend/dist/manifold-backend/
manifold-backend` is a complete standalone product - run it (optionally
`MANIFOLD_MOCK=1`) and open the address that it prints.

To use the dashboard in the app's own window without touching anything real
(quit Manifold first; about a minute):

```bash
cd backend
uv run python ../desktop/window-check/check_window.py /Applications/Manifold.app
```

It takes only the window from that app. The backend and the pages come from the
checkout (`backend/`, `dashboard/out`), in mock mode and with an empty home
folder. The release build runs it on both kinds of Mac.

## CI

`.github/workflows/desktop.yml` builds two .dmgs (macos-15 for Apple
Silicon, macos-15-intel for Intel) and the .msi (windows-2022/x64) on every
`v*` tag or manual dispatch, and uploads them as artifacts. On macOS it then spawns the built bundle's own sidecar path
(the shim) and requires the real MCP JSON-RPC handshake to answer - the
regression this packaging exists to prevent, proven on every build. It also
verifies the app's signature, opens the app and waits for its backend.

## Sharing a build: GitHub Releases, not the git tree

Never commit a `.dmg`/`.msi` into the repo - git isn't built for binary
diffs, and every clone would carry that weight forever. Push a version tag
and CI attaches all three installers to a **GitHub Release** instead: a stable
link at `https://github.com/<org>/<repo>/releases/latest` that anyone can
open and download from, no GitHub login required (unlike the 90-day
build-artifact uploads above, which do require one).

```bash
git tag v0.1.0
git push origin v0.1.0
```

Set the version first, or the app asks its users to update to what they have:
in `backend/pyproject.toml`, `dashboard/package.json`, `desktop/package.json`,
`desktop/src-tauri/Cargo.toml` and `desktop/src-tauri/tauri.conf.json`, and in
the lock files beside them.

The `release` job in the workflow waits for the three builds, then publishes
them together as one release, or nothing when one is missing. When GitHub has no
machine free for one of them within a quarter of an hour it gives that build up;
`.github/workflows/again.yml` then asks again, up to three times. A build that
ran and failed is not started again. Share the
`/releases/latest` URL or the specific `/releases/tag/v0.1.0` link.

> `/releases/latest` resolves to the newest NON-prerelease release, and
> 404s when every release is marked prerelease. If you publish a
> prerelease, share the `/releases/tag/<tag>` link instead - otherwise you
> are handing people a dead URL.

Neither Apple nor Microsoft knows who made these bundles (below), so
anyone downloading one meets a Gatekeeper or SmartScreen warning once. The
release notes say how to get past it.

## Signing - the honest part

No bundle is signed with a developer's name until accounts exist:

- **macOS:** the app is signed **ad hoc** (`"signingIdentity": "-"` in
  `tauri.conf.json`, free, no account). That says the bundle is intact, not
  who made it, so Gatekeeper still blocks a downloaded copy the first time:
  open it once, then System Settings > Privacy & Security > **Open Anyway**
  (macOS 14 and earlier: right-click the app > Open). Do not drop the ad-hoc
  signature: without it an Apple Silicon build carries a signature that does
  not match the bundle, and macOS calls a downloaded copy "damaged" with no
  way to open it. To lose the warning: Apple Developer Program ($99/yr) ->
  Developer ID certificate + notarization, which Tauri does by itself once
  `APPLE_CERTIFICATE`/`APPLE_ID` secrets are set in the workflow.
- **Windows:** the msi is unsigned, and SmartScreen shows "unrecognized
  app" (More info -> Run anyway). Fix = an Authenticode certificate wired
  into the same step.
- Intel Macs get their own dmg (`Manifold_<ver>_x64.dmg`) from the
  `macos-15-intel` runner. GitHub retires its last x86_64 macOS image around
  Aug 2027; after that an Intel build needs a self-hosted Intel runner or a
  local build on an Intel Mac (same steps as above).

## Bundled CLI subcommands

The frozen `manifold-backend` binary ships four CLI modes alongside the default
server (no Python checkout or `uv` required):

- `manifold-backend --mcp` runs the MCP stdio bridge against the running app
  (auto-loading `MANIFOLD_API_TOKEN` from `DATA_ROOT/.env`).
- `manifold-backend --doctor [--handshake]` runs the outside-in wiring
  checklist and real MCP handshake self-test.
- `manifold-backend --agent [args...]` runs the interactive `manifold-agent`
  terminal coding harness CLI against the running app.
- `manifold-backend --demo` runs the demo: invented machines and history, a
  port and a temporary folder of its own, and no GPU that costs anything.

## Known limits

- No auto-update yet; Tauri's updater plugin is the follow-up once builds
  are signed (updates must be signed to be safe). The app does say when there
  is a newer version, in the bell and under Settings: it asks GitHub for the
  newest release number once a day. Switch off "There is a newer version of
  Manifold" under Settings, and it asks nothing.
- If another program has port 8000 when the app starts, Manifold takes the
  next free one (up to 8019) and says so in the bell. The window, the MCP
  bridge, `--doctor` and `--agent` find it by themselves: the backend writes
  its address into `running.json` in the data folder. What you pointed to
  `localhost:8000` yourself does not. `lsof -nP -iTCP:8000 -sTCP:LISTEN`
  shows which program it is. With `MANIFOLD_PORT` set, that port is used or
  the start fails.
