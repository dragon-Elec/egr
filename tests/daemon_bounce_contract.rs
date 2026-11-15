//! Constraint 10 (AGENTS.md): in `--json` mode EVERY failure — including a
//! daemon that dies mid-request — is exactly ONE JSON object on stdout with an
//! actionable `hint`, and a nonzero exit. Empty stdout + exit 0 is the worst
//! failure shape this repo has: a harness that gates on the return code records
//! the blank as a result (this is the shape an audit saw once during a sweep
//! when a daemon bounced under load).
//!
//! These tests drive the REAL binary against a fake daemon that answers `ping`
//! (so `Backend::select` genuinely starts on the remote path) and then FAILS
//! the `embed` request — the two shapes that matter:
//!   - it closes the connection with no reply (a daemon killed mid-embed), and
//!   - it answers with a structured error.
//! Both must produce exit 1 and one JSON object on stdout — never rc 0 + "".
//!
//! **Vehicle is `search`, not `quick`.** `quick`'s rerank deliberately skips a
//! `stub`-prefixed backend ("no semantic model"), so a stub fake daemon never
//! reaches its `embed_batch`. `search`'s query embedding goes through the SAME
//! `RemoteEmbedder::embed_batch` on the SAME socket, so it exercises the exact
//! client path the contract is about. The daemon-client code is shared; the
//! command above it differs, and the contract lives in `main`'s error arm.

use std::io::{Read as _, Write as _};
use std::os::unix::net::{UnixListener, UnixStream};
use std::path::PathBuf;
use std::process::{Command, Output};
use std::time::Duration;

fn exe() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_egr"))
}

struct Env {
    dir: PathBuf,
    root: PathBuf,
    socket: PathBuf,
}

fn tmp(tag: &str) -> Env {
    let dir = std::env::temp_dir().join(format!(
        "egr-it-bounce-{tag}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let root = dir.join("root");
    std::fs::create_dir_all(&root).expect("create root");
    let socket = dir.join("fake.sock");
    Env { dir, root, socket }
}

impl Env {
    /// A one-doc index built with `--no-daemon` (the fixture must not itself
    /// spawn a real daemon).
    fn setup(self) -> Self {
        std::fs::write(
            self.root.join("doc.txt"),
            "the execution provider is selected here\nand the serial queue owns the model\n",
        )
        .expect("write corpus");
        let out = self.egr(&["--no-daemon", "index", ".", "--json"]);
        assert!(
            out.status.success(),
            "index failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        self
    }

    fn egr(&self, args: &[&str]) -> Output {
        Command::new(exe())
            .args(["--embedder", "stub"])
            .args(args)
            .env("EGR_EMBEDDER", "stub")
            // The fake daemon is found only through EGR_SOCKET; no runtime dir.
            .env("EGR_SOCKET", &self.socket)
            .env_remove("XDG_RUNTIME_DIR")
            .env_remove("ORT_DYLIB_PATH")
            .current_dir(&self.root)
            .output()
            .expect("spawn egr")
    }
}

fn stdout(o: &Output) -> String {
    String::from_utf8_lossy(&o.stdout).trim().to_string()
}

/// One JSON object on stdout: balanced braces, no trailing text — the §7.4
/// envelope shape. Mirrors `tests/machine_contract.rs`.
fn bare_json_object(s: &str) -> bool {
    s.starts_with('{') && s.ends_with('}') && s.matches('{').count() == s.matches('}').count()
}

/// 4-byte BE length then body — the wire framing `src/proto.rs` defines.
fn read_frame(stream: &mut UnixStream) -> Option<Vec<u8>> {
    let mut len_buf = [0u8; 4];
    let mut got = 0usize;
    while got < len_buf.len() {
        match stream.read(&mut len_buf[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => {}
            Err(_) => return None,
        }
    }
    if got < len_buf.len() {
        return None;
    }
    let len = u32::from_be_bytes(len_buf) as usize;
    let mut buf = vec![0u8; len];
    stream.read_exact(&mut buf).ok()?;
    Some(buf)
}

fn write_frame(stream: &mut UnixStream, body: &[u8]) {
    let _ = stream.write_all(&(body.len() as u32).to_be_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

/// The stub daemon's ping reply, so the client's identity check passes and the
/// run genuinely starts on the "daemon" arm.
const PING: &[u8] =
    b"{\"version\":\"1\",\"model_id\":\"stub-256\",\"pid\":1,\"uptime_s\":1,\"dim\":256}";

/// `mode`: "close" (EOF on embed) | "refuse" (structured error on embed).
/// Returns a handle that unbinds when dropped.
fn spawn_fake(socket: &PathBuf, mode: &'static str) -> std::thread::JoinHandle<()> {
    std::fs::create_dir_all(socket.parent().unwrap()).expect("socket dir");
    let _ = std::fs::remove_file(socket);
    let listener = UnixListener::bind(socket).expect("bind fake daemon");
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { continue };
            let Some(body) = read_frame(&mut stream) else {
                continue;
            };
            let text = String::from_utf8_lossy(&body);
            if text.contains("\"op\":\"ping\"") {
                write_frame(&mut stream, PING);
            } else if text.contains("\"op\":\"embed\"") {
                match mode {
                    "close" => {
                        // No reply, socket closed: a daemon killed mid-embed.
                        drop(stream);
                    }
                    "refuse" => {
                        write_frame(&mut stream, b"{\"error\":{\"message\":\"fake daemon refused the embed\",\"hint\":\"start a real daemon\"}}");
                    }
                    _ => {}
                }
            }
        }
    })
}

/// A daemon that closes the connection with no reply mid-embed.
#[test]
fn a_daemon_that_dies_mid_embed_is_one_json_object_not_silence() {
    let env = tmp("close").setup();
    let _fake = spawn_fake(&env.socket, "close");
    std::thread::sleep(Duration::from_millis(100)); // let the listener accept

    let out = env.egr(&["search", "execution provider", "--json"]);
    assert_ne!(
        out.status.code(),
        Some(0),
        "a daemon that failed the request must NOT exit 0 (stdout={:?})",
        stdout(&out)
    );
    assert_eq!(out.status.code(), Some(1), "command failure is exit 1");
    let body = stdout(&out);
    assert!(
        !body.is_empty(),
        "stdout must never be empty on a failure: rc={:?}",
        out.status.code()
    );
    assert!(
        bare_json_object(&body),
        "stdout must be ONE JSON object: {body}"
    );
    assert!(
        body.contains("\"error\":{\"message\":"),
        "must carry the §7.4 error object: {body}"
    );
    assert!(
        body.contains("\"hint\":"),
        "must carry an actionable hint: {body}"
    );
    // The hint must name the daemon and the remedy — not "run with --help".
    let lower = body.to_lowercase();
    assert!(
        lower.contains("daemon") && (lower.contains("retry") || lower.contains("--no-daemon")),
        "the hint must be actionable for a dropped daemon request: {body}"
    );
    let _ = std::fs::remove_dir_all(&env.dir);
}

/// A daemon that answers the embed with a structured refusal.
#[test]
fn a_daemon_error_reply_is_one_json_object_not_silence() {
    let env = tmp("refuse").setup();
    let _fake = spawn_fake(&env.socket, "refuse");
    std::thread::sleep(Duration::from_millis(100));

    let out = env.egr(&["search", "execution provider", "--json"]);
    assert_eq!(
        out.status.code(),
        Some(1),
        "a hard daemon refusal is exit 1"
    );
    let body = stdout(&out);
    assert!(
        bare_json_object(&body),
        "stdout must be ONE JSON object: {body}"
    );
    assert!(body.contains("\"error\":{\"message\":"), "{body}");
    assert!(body.contains("\"hint\":"), "{body}");
    let _ = std::fs::remove_dir_all(&env.dir);
}
