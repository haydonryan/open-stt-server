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
async fn main() -> Result<()> {
    if std::env::args().nth(1).as_deref() == Some("update") {
        update().await?;
        return Ok(());
    }
    let mut cfg: Config = argy::from_env();
    // argy cannot attach `env` to a repeating (Vec) option, so source the
    // OPEN_STT_MODELS comma-separated list manually (clap parity).
    if cfg.models.is_empty()
        && let Ok(raw) = std::env::var("OPEN_STT_MODELS")
    {
        for part in raw.split(',') {
            let part = part.trim();
            if !part.is_empty() {
                cfg.models.push(part.parse().unwrap_or_else(|e| {
                    eprintln!("error: invalid value in OPEN_STT_MODELS: {e}");
                    std::process::exit(2);
                }));
            }
        }
    }
    if cfg.models.is_empty() {
        eprintln!("error: the following required arguments were not provided: --model <model>");
        std::process::exit(2);
    }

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

async fn fetch_latest_release() -> Result<GitHubRelease> {
    let url = format!("https://api.github.com/repos/{GITHUB_OWNER}/{GITHUB_REPO}/releases/latest");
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

fn install_binary(new_binary: &Path) -> Result<()> {
    let current_exe = std::env::current_exe()?;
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
    fs::rename(&temp_path, &current_exe)?;
    Ok(())
}

async fn update() -> Result<()> {
    if cfg!(target_os = "windows") {
        anyhow::bail!("Self-update is not supported on Windows for this binary.");
    }
    let current = Version::parse(env!("CARGO_PKG_VERSION"))?;
    let release = fetch_latest_release().await?;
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
    install_binary(&extracted)?;
    println!("Updated {} from {} to {}", binary_name(), current, latest);
    Ok(())
}

#[cfg(test)]
mod tokio_minimal_features_test {
    use tokio::fs;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::sync::Mutex;
    use tokio::task::spawn_blocking;

    #[tokio::test]
    async fn minimal_feature_set_smoke() {
        // fs feature: async file write/read
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("smoke.txt");
        fs::write(&path, b"hello").await.unwrap();
        let contents = fs::read(&path).await.unwrap();
        assert_eq!(&contents, b"hello");

        // sync feature: async Mutex
        let lock = Mutex::new(0usize);
        {
            let mut guard = lock.lock().await;
            *guard += 1;
        }
        assert_eq!(*lock.lock().await, 1);

        // rt feature: spawn_blocking
        let answer = spawn_blocking(|| 40 + 2).await.unwrap();
        assert_eq!(answer, 42);

        // net + io-util features: TCP round trip
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let (mut socket, _peer) = listener.accept().await.unwrap();
            let mut buf = [0u8; 5];
            socket.read_exact(&mut buf).await.unwrap();
            socket.write_all(&buf).await.unwrap();
        });
        let mut client = TcpStream::connect(addr).await.unwrap();
        client.write_all(b"hello").await.unwrap();
        let mut echoed = [0u8; 5];
        client.read_exact(&mut echoed).await.unwrap();
        assert_eq!(&echoed, b"hello");
        server.await.unwrap();
    }
}

#[cfg(test)]
mod release_profile_test {
    #[test]
    fn release_profile_is_hardened() {
        let manifest = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
            .expect("Cargo.toml must be readable");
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
    }
}

#[cfg(test)]
mod config_tests {
    use super::*;

    #[test]
    fn parses_models_from_comma_separated_flag() {
        let cfg = Config::from_args(
            &["open-stt-server"],
            &["--model", "whisper-tiny,whisper-base"],
        )
        .expect("should parse");
        assert_eq!(
            cfg.models,
            vec![STTModel::WhisperTiny, STTModel::WhisperBase]
        );
        assert_eq!(cfg.port, 8080);
        assert_eq!(cfg.log_level, "info");
    }

    #[test]
    fn parses_repeated_model_flags() {
        let cfg = Config::from_args(
            &["open-stt-server"],
            &["--model", "whisper-tiny", "--model", "whisper-base"],
        )
        .expect("should parse");
        assert_eq!(
            cfg.models,
            vec![STTModel::WhisperTiny, STTModel::WhisperBase]
        );
    }

    #[test]
    fn rejects_unknown_model() {
        let err =
            Config::from_args(&["open-stt-server"], &["--model", "whisper-ultra"]).unwrap_err();
        assert!(err.output.contains("Unknown model"));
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
mod target_triplet_tests {
    use super::target_triplet;

    #[test]
    fn maps_supported_platforms() {
        assert_eq!(
            target_triplet("linux", "x86_64", "gnu").unwrap(),
            ("x86_64-unknown-linux-gnu", "tar.gz")
        );
        assert_eq!(
            target_triplet("linux", "x86_64", "musl").unwrap(),
            ("x86_64-unknown-linux-musl", "tar.gz")
        );
        assert_eq!(
            target_triplet("linux", "aarch64", "gnu").unwrap(),
            ("aarch64-unknown-linux-gnu", "tar.gz")
        );
        assert_eq!(
            target_triplet("macos", "x86_64", "").unwrap(),
            ("x86_64-apple-darwin", "tar.gz")
        );
        assert_eq!(
            target_triplet("macos", "aarch64", "").unwrap(),
            ("aarch64-apple-darwin", "tar.gz")
        );
        assert_eq!(
            target_triplet("windows", "x86_64", "msvc").unwrap(),
            ("x86_64-pc-windows-msvc", "zip")
        );
        assert_eq!(
            target_triplet("windows", "aarch64", "msvc").unwrap(),
            ("aarch64-pc-windows-msvc", "zip")
        );
    }

    #[test]
    fn rejects_unsupported_platform() {
        let err = target_triplet("freebsd", "x86_64", "gnu").unwrap_err();
        assert!(err.to_string().contains("unsupported target platform"));
    }

    #[test]
    fn rejects_unknown_linux_x86_64_env() {
        let err = target_triplet("linux", "x86_64", "android").unwrap_err();
        assert!(err.to_string().contains("unsupported target platform"));
    }
}
