use anyhow::Result;
use axum::{
    Router,
    routing::{get, post},
};
use flate2::read::GzDecoder;
use log::info;
use semver::Version;
use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::Path;
use std::sync::Arc;
use tar::Archive;
use tempfile::tempdir;
use tokio::net::TcpListener;
use tokio::sync::Mutex;
use zip::ZipArchive;

mod audio;
mod models;
mod server;

use models::{
    DevicePreference, ModelInstance, SharedModel, load_model_blocking, stt_model::STTModel,
};
use server::{routes, state::AppState};

use argy::FromArgs;

/// A Whisper-compatible STT API server.
///
/// All options can also be set via environment variables (shown in brackets).
//
// `Config` is intentionally non-`pub`: argy's `FromArgs` derive cannot be
// applied to a `pub` struct (it would leak the generated flatten-contribution
// type, error E0446). It lives at the crate root where `main` uses it.
#[derive(FromArgs, Debug, Clone)]
struct Config {
    /// port to listen on.
    #[argy(option, env = "OPEN_STT_PORT", default = "8080")]
    pub port: u16,

    /// model(s) to load at startup. Can be specified multiple times.
    /// Set `OPEN_STT_MODELS` as a comma-separated list (e.g. "whisper-base,whisper-small").
    #[argy(option, long = "model", value_delimiter = ',')]
    pub models: Vec<STTModel>,

    /// default model to use when the request does not specify one,
    /// or when the requested model is not loaded. Defaults to the first
    /// model in --model list.
    #[argy(option, env = "OPEN_STT_DEFAULT_MODEL")]
    pub default_model: Option<STTModel>,

    /// force CPU inference even if CUDA is available.
    #[argy(switch, env = "OPEN_STT_FORCE_CPU")]
    pub force_cpu: bool,

    /// download model files from `HuggingFace` if not already cached.
    /// Without this flag, the server will fail to start if any model is missing.
    #[argy(switch, env = "OPEN_STT_DOWNLOAD")]
    pub download: bool,

    /// optional API key. If set, all requests must include
    /// "Authorization: Bearer <key>" header.
    #[argy(option, env = "OPEN_STT_API_KEY")]
    pub api_key: Option<String>,

    /// log level (error, warn, info, debug, trace).
    #[argy(option, env = "RUST_LOG", default = "String::from(\"info\")")]
    pub log_level: String,
}

impl Config {
    /// Returns the effective default model (first in list if not explicitly set).
    fn effective_default_model(&self) -> STTModel {
        self.default_model.unwrap_or_else(|| self.models[0])
    }
}

const GITHUB_OWNER: &str = "haydonryan";
const GITHUB_REPO: &str = "open-stt-server";

#[derive(serde::Deserialize)]
struct GitHubRelease {
    tag_name: String,
    assets: Vec<GitHubAsset>,
}

#[derive(serde::Deserialize)]
struct GitHubAsset {
    name: String,
    browser_download_url: String,
}

#[tokio::main]
async fn main() -> std::process::ExitCode {
    match run(std::env::args().collect()).await {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(err) => err.downcast_ref::<ConfigError>().map_or_else(
            || {
                eprintln!("Error: {err}");
                std::process::ExitCode::FAILURE
            },
            |config_err| {
                eprintln!("{config_err}");
                std::process::ExitCode::from(2)
            },
        ),
    }
}

async fn run(args: Vec<String>) -> Result<()> {
    if update_requested(&args) {
        let release_url =
            format!("https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_REPO}/releases/latest");
        update(&release_url, &std::env::current_exe()?).await?;
        return Ok(());
    }
    let mut cfg: Config = argy::from_env();
    // argy cannot attach `env` to a repeating (Vec) option, so source the
    // OPEN_STT_MODELS comma-separated list manually (clap parity).
    let env_value = std::env::var("OPEN_STT_MODELS").ok();
    apply_env_models(&mut cfg, env_value)?;
    validate_config(&cfg)?;

    // Initialise logging
    env_logger::Builder::new()
        .parse_filters(&cfg.log_level)
        .init();

    info!("open-stt-server starting up");
    info!("Models to load: {:?}", cfg.models);

    // Optionally download model files
    if cfg.download {
        info!("--download flag set, ensuring all models are available...");
        for model in &cfg.models {
            models::download::ensure_model_downloaded(model).await?;
        }
    }

    // Load models (blocking, done before serving)
    let mut loaded: HashMap<STTModel, SharedModel> = HashMap::new();

    for model in &cfg.models {
        info!("Loading model: {model}");
        let model_clone = *model;
        let preference = if cfg.force_cpu {
            DevicePreference::ForceCpu
        } else {
            DevicePreference::Auto
        };

        let instance: ModelInstance =
            tokio::task::spawn_blocking(move || load_model_blocking(model_clone, preference))
                .await??;

        let shared: SharedModel = Arc::new(Mutex::new(instance));
        loaded.insert(*model, shared);
        info!("Model loaded: {model}");
    }

    let default_model = cfg.effective_default_model();
    info!("Default model: {default_model}");

    let state = AppState::new(loaded, default_model, cfg.api_key.clone());

    // Build router
    let app = Router::new()
        .route("/health", get(routes::health))
        .route("/v1/models", get(routes::list_models))
        .route("/v1/audio/transcriptions", post(routes::transcribe))
        .with_state(state);

    let addr = format!("0.0.0.0:{}", cfg.port);
    let listener = TcpListener::bind(&addr).await?;
    info!("Listening on http://{addr}");
    info!("Endpoints:");
    info!("  GET  /health");
    info!("  GET  /v1/models");
    info!("  POST /v1/audio/transcriptions");

    axum::serve(listener, app).await?;

    Ok(())
}

/// Configuration failures that must exit with the CLI usage code.
#[derive(Debug)]
enum ConfigError {
    InvalidEnvModels(String),
    MissingModels,
}

impl std::fmt::Display for ConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidEnvModels(message) => write!(f, "{message}"),
            Self::MissingModels => {
                write!(
                    f,
                    "error: the following required arguments were not provided: --model <model>"
                )
            }
        }
    }
}

impl std::error::Error for ConfigError {}

fn update_requested(args: &[String]) -> bool {
    args.get(1).map(String::as_str) == Some("update")
}

fn models_env_raw(models: &[STTModel], env_value: Option<String>) -> Option<String> {
    if models.is_empty() { env_value } else { None }
}

fn apply_env_models(cfg: &mut Config, env_value: Option<String>) -> Result<(), ConfigError> {
    if let Some(raw) = models_env_raw(&cfg.models, env_value) {
        let models = models_from_env(&raw).map_err(ConfigError::InvalidEnvModels)?;
        cfg.models.extend(models);
    }
    Ok(())
}

const fn validate_config(cfg: &Config) -> Result<(), ConfigError> {
    if cfg.models.is_empty() {
        Err(ConfigError::MissingModels)
    } else {
        Ok(())
    }
}

fn models_from_env(raw: &str) -> Result<Vec<STTModel>, String> {
    let mut models = Vec::new();
    for part in raw.split(',') {
        let part = part.trim();
        if !part.is_empty() {
            let model = part
                .parse()
                .map_err(|e| format!("error: invalid value in OPEN_STT_MODELS: {e}"))?;
            models.push(model);
        }
    }
    Ok(models)
}

const fn binary_name() -> &'static str {
    env!("CARGO_PKG_NAME")
}

fn target_triplet_and_archive() -> Result<(&'static str, &'static str)> {
    let env = if cfg!(target_env = "musl") {
        "musl"
    } else if cfg!(target_env = "gnu") {
        "gnu"
    } else {
        ""
    };
    target_triplet(std::env::consts::OS, std::env::consts::ARCH, env)
}

fn target_triplet(os: &str, arch: &str, env: &str) -> Result<(&'static str, &'static str)> {
    match (os, arch) {
        ("linux", "x86_64") => match env {
            "gnu" => Ok(("x86_64-unknown-linux-gnu", "tar.gz")),
            "musl" => Ok(("x86_64-unknown-linux-musl", "tar.gz")),
            _ => Err(anyhow::anyhow!(
                "unsupported target platform for self-update"
            )),
        },
        ("linux", "aarch64") => Ok(("aarch64-unknown-linux-gnu", "tar.gz")),
        ("macos", "x86_64") => Ok(("x86_64-apple-darwin", "tar.gz")),
        ("macos", "aarch64") => Ok(("aarch64-apple-darwin", "tar.gz")),
        ("windows", "x86_64") => Ok(("x86_64-pc-windows-msvc", "zip")),
        ("windows", "aarch64") => Ok(("aarch64-pc-windows-msvc", "zip")),
        _ => Err(anyhow::anyhow!(
            "unsupported target platform for self-update"
        )),
    }
}

fn parse_release_version(tag_name: &str) -> Result<Version> {
    let normalized = tag_name.strip_prefix('v').unwrap_or(tag_name);
    Ok(Version::parse(normalized)?)
}

async fn fetch_latest_release(url: &str) -> Result<GitHubRelease> {
    Ok(reqwest::Client::new()
        .get(url)
        .header(reqwest::header::USER_AGENT, "open-stt-server")
        .header(reqwest::header::ACCEPT, "application/vnd.github+json")
        .send()
        .await?
        .error_for_status()?
        .json::<GitHubRelease>()
        .await?)
}

async fn download_file(url: &str, dest: &Path) -> Result<()> {
    let bytes = reqwest::Client::new()
        .get(url)
        .header(reqwest::header::USER_AGENT, "open-stt-server")
        .send()
        .await?
        .error_for_status()?
        .bytes()
        .await?;
    tokio::fs::write(dest, bytes).await?;
    Ok(())
}

fn extract_release_asset(archive_path: &Path, output_path: &Path) -> Result<()> {
    if archive_path.extension().and_then(|s| s.to_str()) == Some("zip") {
        let file = fs::File::open(archive_path)?;
        let mut archive = ZipArchive::new(file)?;
        for i in 0..archive.len() {
            let mut entry = archive.by_index(i)?;
            let name = entry.name()?.to_string();
            if Path::new(&name).file_name().and_then(|s| s.to_str()) == Some(binary_name()) {
                let mut output = fs::File::create(output_path)?;
                io::copy(&mut entry, &mut output)?;
                return Ok(());
            }
        }
    } else {
        let file = fs::File::open(archive_path)?;
        let decompressed = GzDecoder::new(file);
        let mut archive = Archive::new(decompressed);
        for entry in archive.entries()? {
            let mut entry = entry?;
            let path = entry.path()?;
            if path.file_name().and_then(|s| s.to_str()) == Some(binary_name()) {
                entry.unpack(output_path)?;
                return Ok(());
            }
        }
    }
    anyhow::bail!("Binary not found in release archive");
}

fn install_binary(new_binary: &Path, current_exe: &Path) -> Result<()> {
    let current_dir = current_exe
        .parent()
        .ok_or_else(|| anyhow::anyhow!("Failed to determine executable directory"))?;
    let temp_path = current_dir.join(format!("{}.new", binary_name()));
    fs::copy(new_binary, &temp_path)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mut perms = fs::metadata(&temp_path)?.permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&temp_path, perms)?;
    }
    fs::rename(&temp_path, current_exe)?;
    Ok(())
}

async fn update(release_url: &str, install_target: &Path) -> Result<()> {
    if cfg!(target_os = "windows") {
        anyhow::bail!("Self-update is not supported on Windows for this binary.");
    }
    let current = Version::parse(env!("CARGO_PKG_VERSION"))?;
    let release = fetch_latest_release(release_url).await?;
    let latest = parse_release_version(&release.tag_name)?;
    if latest <= current {
        println!("Already on the latest version ({current})");
        return Ok(());
    }
    let (target, archive_ext) = target_triplet_and_archive()?;
    let asset_name = format!("{}-{}.{}", binary_name(), target, archive_ext);
    let asset = release
        .assets
        .iter()
        .find(|a| a.name == asset_name)
        .ok_or_else(|| anyhow::anyhow!("missing release asset"))?;
    let dir = tempdir()?;
    let archive_path = dir.path().join(&asset.name);
    let extracted = dir.path().join(binary_name());
    download_file(&asset.browser_download_url, &archive_path).await?;
    extract_release_asset(&archive_path, &extracted)?;
    install_binary(&extracted, install_target)?;
    println!("Updated {} from {} to {}", binary_name(), current, latest);
    Ok(())
}

#[cfg(test)]
mod tokio_minimal_features_test {
    use anyhow::Result;
    use tokio::fs;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::Mutex;
    use tokio::task::spawn_blocking;

    #[tokio::test]
    async fn minimal_feature_set_smoke() -> Result<()> {
        // fs feature: async file write/read
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("smoke.txt");
        fs::write(&path, b"hello").await?;
        let contents = fs::read(&path).await?;
        assert_eq!(&contents, b"hello");

        // sync feature: async Mutex
        let lock = Mutex::new(0usize);
        {
            let mut guard = lock.lock().await;
            *guard += 1;
        }
        assert_eq!(*lock.lock().await, 1);

        // rt feature: spawn_blocking
        let answer = spawn_blocking(|| 40 + 2).await?;
        assert_eq!(answer, 42);

        // net + io-util features: TCP round trip
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let server = tokio::spawn(async move {
            let (mut socket, _peer) = listener.accept().await?;
            let mut buf = [0u8; 5];
            socket.read_exact(&mut buf).await?;
            socket.write_all(&buf).await?;
            Ok::<(), anyhow::Error>(())
        });
        let mut client = TcpStream::connect(addr).await?;
        client.write_all(b"hello").await?;
        let mut echoed = [0u8; 5];
        client.read_exact(&mut echoed).await?;
        assert_eq!(&echoed, b"hello");
        server.await??;
        Ok(())
    }
}

#[cfg(test)]
mod release_profile_test {
    use anyhow::Result;

    #[test]
    fn release_profile_is_hardened() -> Result<()> {
        let manifest = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))?;
        let profile = manifest
            .split("[profile.release]")
            .nth(1)
            .and_then(|s| s.split('[').next())
            .unwrap_or("");
        assert!(profile.contains("lto = \"fat\""), "release lto must be fat");
        assert!(
            profile.contains("codegen-units = 1"),
            "release codegen-units must be 1"
        );
        assert!(
            profile.contains("strip = \"symbols\""),
            "release strip must be symbols"
        );
        Ok(())
    }
}

#[cfg(test)]
mod config_tests {
    use super::*;
    use anyhow::{Result, anyhow};

    #[test]
    fn parses_models_from_comma_separated_flag() -> Result<()> {
        let cfg = Config::from_args(
            &["open-stt-server"],
            &["--model", "whisper-tiny,whisper-base"],
        )
        .map_err(|e| anyhow!("expected config to parse: {e:?}"))?;
        assert_eq!(
            cfg.models,
            vec![STTModel::WhisperTiny, STTModel::WhisperBase]
        );
        assert_eq!(cfg.port, 8080);
        assert_eq!(cfg.log_level, "info");
        Ok(())
    }

    #[test]
    fn parses_repeated_model_flags() -> Result<()> {
        let cfg = Config::from_args(
            &["open-stt-server"],
            &["--model", "whisper-tiny", "--model", "whisper-base"],
        )
        .map_err(|e| anyhow!("expected config to parse: {e:?}"))?;
        assert_eq!(
            cfg.models,
            vec![STTModel::WhisperTiny, STTModel::WhisperBase]
        );
        Ok(())
    }

    #[test]
    fn rejects_unknown_model() -> Result<()> {
        let Err(err) = Config::from_args(&["open-stt-server"], &["--model", "whisper-ultra"])
        else {
            return Err(anyhow!("expected unknown model error"));
        };
        assert!(err.output.contains("Unknown model"));
        Ok(())
    }

    #[test]
    fn effective_default_model_falls_back_to_first_model() {
        let config = Config {
            port: 8080,
            models: vec![STTModel::WhisperTiny, STTModel::WhisperBase],
            default_model: None,
            force_cpu: false,
            download: false,
            api_key: None,
            log_level: "info".to_string(),
        };
        assert_eq!(config.effective_default_model(), STTModel::WhisperTiny);
    }

    #[test]
    fn effective_default_model_prefers_explicit_setting() {
        let config = Config {
            port: 8080,
            models: vec![STTModel::WhisperTiny, STTModel::WhisperBase],
            default_model: Some(STTModel::WhisperBase),
            force_cpu: false,
            download: false,
            api_key: None,
            log_level: "info".to_string(),
        };
        assert_eq!(config.effective_default_model(), STTModel::WhisperBase);
    }
}

#[cfg(test)]
mod self_update_tests {
    use super::*;
    use anyhow::{Result, anyhow};
    use std::io::Write as _;
    #[cfg(unix)]
    use std::os::unix::fs::PermissionsExt;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    fn zip_with_entry(name: &str, contents: &[u8]) -> Result<Vec<u8>> {
        let mut writer = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
        writer.start_file(name, zip::write::SimpleFileOptions::default())?;
        writer.write_all(contents)?;
        Ok(writer.finish()?.into_inner())
    }

    fn tar_gz_with_entry(name: &str, contents: &[u8]) -> Result<Vec<u8>> {
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
        {
            let mut builder = tar::Builder::new(&mut encoder);
            let mut header = tar::Header::new_gnu();
            header.set_path(name)?;
            header.set_size(u64::try_from(contents.len())?);
            header.set_mode(0o755);
            header.set_cksum();
            builder.append(&header, contents)?;
            builder.finish()?;
        }
        Ok(encoder.finish()?)
    }

    async fn read_request(socket: &mut tokio::net::TcpStream) -> Result<Vec<u8>> {
        let mut request = Vec::new();
        let mut buf = [0u8; 1024];
        loop {
            let read = socket.read(&mut buf).await?;
            if read == 0 {
                break;
            }
            request.extend_from_slice(&buf[..read]);
            if request.windows(4).any(|window| window == b"\r\n\r\n") {
                break;
            }
        }
        Ok(request)
    }

    async fn spawn_http_server(
        payload: Vec<u8>,
        status_line: &'static str,
    ) -> Result<(String, tokio::task::JoinHandle<Result<()>>)> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let handle = tokio::spawn(async move {
            let (mut socket, _peer) = listener.accept().await?;
            let request = read_request(&mut socket).await?;
            let request_text = String::from_utf8_lossy(&request).to_lowercase();
            let authorized = request_text.contains("user-agent: open-stt-server");
            let (status, body) = if authorized {
                (status_line, payload)
            } else {
                ("HTTP/1.1 403 Forbidden", Vec::new())
            };
            let headers = format!(
                "{status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            socket.write_all(headers.as_bytes()).await?;
            socket.write_all(&body).await?;
            Ok(())
        });
        Ok((format!("http://{addr}/file"), handle))
    }

    async fn spawn_release_server(
        tag_name: &str,
        asset_names: &[String],
        archive: Vec<u8>,
        downloads: Arc<AtomicUsize>,
        max_requests: usize,
    ) -> Result<(String, tokio::task::JoinHandle<Result<()>>)> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let tag_name = tag_name.to_string();
        let asset_names = asset_names.to_vec();
        let handle = tokio::spawn(async move {
            let mut assets = Vec::new();
            for name in &asset_names {
                assets.push(format!(
                    r#"{{"name":"{name}","browser_download_url":"http://{addr}/assets/{name}"}}"#
                ));
            }
            let release_json = format!(
                r#"{{"tag_name":"{tag_name}","assets":[{}]}}"#,
                assets.join(",")
            );
            for _ in 0..max_requests {
                let Ok((mut socket, _peer)) = listener.accept().await else {
                    break;
                };
                let request = read_request(&mut socket).await?;
                let request_text = String::from_utf8_lossy(&request);
                let first_line = request_text.lines().next().unwrap_or("");
                let (found, body) = if first_line.contains("/releases/latest") {
                    (true, release_json.clone().into_bytes())
                } else if first_line.contains("/assets/") {
                    downloads.fetch_add(1, Ordering::SeqCst);
                    (true, archive.clone())
                } else {
                    (false, Vec::new())
                };
                let status = if found {
                    "HTTP/1.1 200 OK"
                } else {
                    "HTTP/1.1 404 Not Found"
                };
                let headers = format!(
                    "{status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                socket.write_all(headers.as_bytes()).await?;
                socket.write_all(&body).await?;
            }
            Ok(())
        });
        Ok((format!("http://{addr}/releases/latest"), handle))
    }

    #[test]
    fn binary_name_is_package_name() {
        assert_eq!(binary_name(), "open-stt-server");
    }

    #[test]
    fn target_triplet_and_archive_matches_host() -> Result<()> {
        let result = target_triplet_and_archive();
        let expected = if cfg!(all(
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "gnu"
        )) {
            Some(("x86_64-unknown-linux-gnu", "tar.gz"))
        } else if cfg!(all(
            target_os = "linux",
            target_arch = "x86_64",
            target_env = "musl"
        )) {
            Some(("x86_64-unknown-linux-musl", "tar.gz"))
        } else if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
            Some(("aarch64-unknown-linux-gnu", "tar.gz"))
        } else if cfg!(all(target_os = "macos", target_arch = "x86_64")) {
            Some(("x86_64-apple-darwin", "tar.gz"))
        } else if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            Some(("aarch64-apple-darwin", "tar.gz"))
        } else if cfg!(all(target_os = "windows", target_arch = "x86_64")) {
            Some(("x86_64-pc-windows-msvc", "zip"))
        } else if cfg!(all(target_os = "windows", target_arch = "aarch64")) {
            Some(("aarch64-pc-windows-msvc", "zip"))
        } else {
            None
        };
        if let Some(expected) = expected {
            assert_eq!(result?, expected);
        } else {
            assert!(result.is_err());
        }
        Ok(())
    }

    #[test]
    fn parse_release_version_strips_v_prefix() -> Result<()> {
        assert_eq!(parse_release_version("v1.2.3")?, Version::new(1, 2, 3));
        assert_eq!(parse_release_version("1.2.3")?, Version::new(1, 2, 3));
        Ok(())
    }

    #[test]
    fn parse_release_version_rejects_invalid_tags() {
        assert!(parse_release_version("not-a-version").is_err());
    }

    #[tokio::test]
    async fn download_file_writes_bytes_from_server() -> Result<()> {
        let payload = b"release archive bytes".to_vec();
        let (url, server) = spawn_http_server(payload.clone(), "HTTP/1.1 200 OK").await?;
        let dir = tempfile::tempdir()?;
        let dest = dir.path().join("asset.tar.gz");
        download_file(&url, &dest).await?;
        assert_eq!(fs::read(&dest)?, payload);
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn download_file_returns_error_for_failed_status() -> Result<()> {
        let (url, server) =
            spawn_http_server(Vec::new(), "HTTP/1.1 500 Internal Server Error").await?;
        let dir = tempfile::tempdir()?;
        let dest = dir.path().join("asset.tar.gz");
        assert!(download_file(&url, &dest).await.is_err());
        assert!(!dest.exists());
        server.await??;
        Ok(())
    }

    #[test]
    fn extract_release_asset_extracts_binary_from_zip() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let archive = dir.path().join("release.zip");
        let output = dir.path().join("extracted");
        fs::write(
            &archive,
            zip_with_entry("release/open-stt-server", b"zip binary")?,
        )?;
        extract_release_asset(&archive, &output)?;
        assert_eq!(fs::read(&output)?, b"zip binary");
        Ok(())
    }

    #[test]
    fn extract_release_asset_errors_when_zip_lacks_binary() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let archive = dir.path().join("release.zip");
        let output = dir.path().join("extracted");
        fs::write(
            &archive,
            zip_with_entry("release/README.txt", b"no binary")?,
        )?;
        let Err(err) = extract_release_asset(&archive, &output) else {
            return Err(anyhow!("expected missing binary error"));
        };
        assert!(
            err.to_string()
                .contains("Binary not found in release archive")
        );
        Ok(())
    }

    #[test]
    fn extract_release_asset_extracts_binary_from_tar() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let archive = dir.path().join("release.tar.gz");
        let output = dir.path().join("extracted");
        fs::write(
            &archive,
            tar_gz_with_entry("open-stt-server", b"tar binary")?,
        )?;
        extract_release_asset(&archive, &output)?;
        assert_eq!(fs::read(&output)?, b"tar binary");
        Ok(())
    }

    #[test]
    fn extract_release_asset_errors_when_tar_lacks_binary() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let archive = dir.path().join("release.tar.gz");
        let output = dir.path().join("extracted");
        fs::write(&archive, tar_gz_with_entry("README.txt", b"no binary")?)?;
        let Err(err) = extract_release_asset(&archive, &output) else {
            return Err(anyhow!("expected missing binary error"));
        };
        assert!(
            err.to_string()
                .contains("Binary not found in release archive")
        );
        Ok(())
    }

    #[test]
    fn install_binary_replaces_target_and_sets_executable_mode() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("downloaded");
        let target = dir.path().join("open-stt-server");
        fs::write(&source, b"new executable")?;
        install_binary(&source, &target)?;
        assert_eq!(fs::read(&target)?, b"new executable");
        #[cfg(unix)]
        {
            let mode = fs::metadata(&target)?.permissions().mode() & 0o777;
            assert_eq!(mode, 0o755);
        }
        assert!(!dir.path().join("open-stt-server.new").exists());
        Ok(())
    }

    #[test]
    fn install_binary_errors_without_parent_directory() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let source = dir.path().join("downloaded");
        fs::write(&source, b"new executable")?;
        let Err(err) = install_binary(&source, Path::new("/")) else {
            return Err(anyhow!("expected invalid install target error"));
        };
        assert!(
            err.to_string()
                .contains("Failed to determine executable directory")
        );
        Ok(())
    }

    #[tokio::test]
    async fn update_installs_newer_release_from_server() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let install_target = dir.path().join("installed");
        let (target_triplet, archive_ext) = target_triplet_and_archive()?;
        let asset_name = format!("{}-{target_triplet}.{archive_ext}", binary_name());
        let archive = tar_gz_with_entry(binary_name(), b"updated binary")?;
        let downloads = Arc::new(AtomicUsize::new(0));
        let (url, server) =
            spawn_release_server("v9.9.9", &[asset_name], archive, Arc::clone(&downloads), 2)
                .await?;
        update(&url, &install_target).await?;
        assert_eq!(fs::read(&install_target)?, b"updated binary");
        assert_eq!(downloads.load(Ordering::SeqCst), 1);
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn update_skips_when_already_latest() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let install_target = dir.path().join("installed");
        let (target_triplet, archive_ext) = target_triplet_and_archive()?;
        let asset_name = format!("{}-{target_triplet}.{archive_ext}", binary_name());
        let current_tag = format!("v{}", env!("CARGO_PKG_VERSION"));
        let downloads = Arc::new(AtomicUsize::new(0));
        let (url, server) = spawn_release_server(
            &current_tag,
            &[asset_name],
            Vec::new(),
            Arc::clone(&downloads),
            1,
        )
        .await?;
        update(&url, &install_target).await?;
        assert_eq!(downloads.load(Ordering::SeqCst), 0);
        assert!(!install_target.exists());
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn update_errors_when_release_lacks_asset() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let install_target = dir.path().join("installed");
        let downloads = Arc::new(AtomicUsize::new(0));
        let (url, server) =
            spawn_release_server("v9.9.9", &[], Vec::new(), Arc::clone(&downloads), 1).await?;
        let Err(err) = update(&url, &install_target).await else {
            return Err(anyhow!("expected missing release asset error"));
        };
        assert!(err.to_string().contains("missing release asset"));
        assert_eq!(downloads.load(Ordering::SeqCst), 0);
        server.await??;
        Ok(())
    }

    #[test]
    fn update_requested_detects_update_subcommand() {
        assert!(update_requested(&[
            "open-stt-server".to_string(),
            "update".to_string()
        ]));
        assert!(!update_requested(&[
            "open-stt-server".to_string(),
            "serve".to_string()
        ]));
        assert!(!update_requested(&["open-stt-server".to_string()]));
    }

    #[test]
    fn models_env_raw_returns_env_only_when_models_empty() {
        assert_eq!(
            models_env_raw(&[], Some("whisper-tiny".to_string())),
            Some("whisper-tiny".to_string())
        );
        assert_eq!(
            models_env_raw(&[STTModel::WhisperTiny], Some("whisper-base".to_string())),
            None
        );
        assert_eq!(models_env_raw(&[], None), None);
    }

    #[test]
    fn models_from_env_skips_empty_parts() -> Result<()> {
        let models =
            models_from_env(" whisper-tiny , , whisper-base ").map_err(|e| anyhow!("{e}"))?;
        assert_eq!(models, vec![STTModel::WhisperTiny, STTModel::WhisperBase]);
        Ok(())
    }

    #[test]
    fn models_from_env_rejects_invalid_models() -> Result<()> {
        let Err(err) = models_from_env("whisper-tiny,whisper-ultra") else {
            return Err(anyhow!("expected invalid model error"));
        };
        assert!(err.contains("invalid value in OPEN_STT_MODELS"));
        Ok(())
    }
}

#[cfg(test)]
mod target_triplet_tests {
    use super::target_triplet;
    use anyhow::{Result, anyhow};

    #[test]
    fn maps_supported_platforms() -> Result<()> {
        assert_eq!(
            target_triplet("linux", "x86_64", "gnu")?,
            ("x86_64-unknown-linux-gnu", "tar.gz")
        );
        assert_eq!(
            target_triplet("linux", "x86_64", "musl")?,
            ("x86_64-unknown-linux-musl", "tar.gz")
        );
        assert_eq!(
            target_triplet("linux", "aarch64", "gnu")?,
            ("aarch64-unknown-linux-gnu", "tar.gz")
        );
        assert_eq!(
            target_triplet("macos", "x86_64", "")?,
            ("x86_64-apple-darwin", "tar.gz")
        );
        assert_eq!(
            target_triplet("macos", "aarch64", "")?,
            ("aarch64-apple-darwin", "tar.gz")
        );
        assert_eq!(
            target_triplet("windows", "x86_64", "msvc")?,
            ("x86_64-pc-windows-msvc", "zip")
        );
        assert_eq!(
            target_triplet("windows", "aarch64", "msvc")?,
            ("aarch64-pc-windows-msvc", "zip")
        );
        Ok(())
    }

    #[test]
    fn rejects_unsupported_platform() -> Result<()> {
        let Err(err) = target_triplet("freebsd", "x86_64", "gnu") else {
            return Err(anyhow!("expected unsupported platform error"));
        };
        assert!(err.to_string().contains("unsupported target platform"));
        Ok(())
    }

    #[test]
    fn rejects_unknown_linux_x86_64_env() -> Result<()> {
        let Err(err) = target_triplet("linux", "x86_64", "android") else {
            return Err(anyhow!("expected unsupported platform error"));
        };
        assert!(err.to_string().contains("unsupported target platform"));
        Ok(())
    }
}
