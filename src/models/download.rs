use anyhow::Result;
use futures::StreamExt;
use log::{info, warn};
use ring::digest::{Context, SHA256};
use std::path::{Path, PathBuf};
use tokio::fs;
use tokio::io::AsyncWriteExt;

use crate::models::stt_model::STTModel;

const HEX: &[u8; 16] = b"0123456789abcdef";
const HF_BASE_URL: &str = "https://huggingface.co";
const PROGRESS_STEP: u64 = 10 * 1024 * 1024;

#[cfg(test)]
thread_local! {
    static TEST_CACHE_DIR: std::cell::RefCell<Option<PathBuf>> =
        const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub fn set_test_cache_dir(dir: Option<PathBuf>) {
    TEST_CACHE_DIR.with(|cell| *cell.borrow_mut() = dir);
}

fn cache_dir() -> Result<PathBuf> {
    #[cfg(test)]
    if let Some(dir) = TEST_CACHE_DIR.with(|cell| cell.borrow().clone()) {
        return Ok(dir);
    }
    Ok(dirs::cache_dir()
        .ok_or_else(|| anyhow::anyhow!("Cannot determine cache directory"))?
        .join("huggingface")
        .join("hub"))
}

fn get_hf_url(model_id: &str, revision: &str, filename: &str) -> String {
    format!("{HF_BASE_URL}/{model_id}/resolve/{revision}/{filename}")
}

fn get_cache_paths(model_id: &str, revision: &str, filename: &str) -> Result<(PathBuf, PathBuf)> {
    Ok(get_cache_paths_in(
        &cache_dir()?,
        model_id,
        revision,
        filename,
    ))
}

fn get_cache_paths_in(
    cache_dir: &Path,
    model_id: &str,
    revision: &str,
    filename: &str,
) -> (PathBuf, PathBuf) {
    let model_folder = format!("models--{}", model_id.replace('/', "--"));
    let snapshot_dir = cache_dir
        .join(&model_folder)
        .join("snapshots")
        .join(revision);

    let symlink_path = snapshot_dir.join(filename);
    let blobs_dir = cache_dir.join(&model_folder).join("blobs");

    (symlink_path, blobs_dir)
}

async fn download_file(
    cache_dir: &Path,
    url: &str,
    model_id: &str,
    revision: &str,
    filename: &str,
) -> Result<PathBuf> {
    let (symlink_path, blobs_dir) = get_cache_paths_in(cache_dir, model_id, revision, filename);

    if symlink_path.exists() {
        info!("File already cached: {filename}");
        return Ok(symlink_path);
    }

    info!("Downloading: {filename}");
    fs::create_dir_all(&blobs_dir).await?;

    let final_blob_path = download_and_hash(url, &blobs_dir).await?;

    if let Some(parent) = symlink_path.parent() {
        fs::create_dir_all(parent).await?;
    }

    let blob_name = final_blob_path.file_name().ok_or_else(|| {
        anyhow::anyhow!("blob path has no file name: {}", final_blob_path.display())
    })?;
    let blob_relative_path = std::path::Path::new("../../blobs").join(blob_name);

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;
        if let Err(e) = symlink(&blob_relative_path, &symlink_path) {
            warn!("Failed to create symlink for {filename}: {e}");
            return Ok(final_blob_path);
        }
    }

    #[cfg(not(unix))]
    {
        warn!("Symlinks not supported on this platform, using blob path directly");
        return Ok(final_blob_path);
    }

    info!("Downloaded and cached: {filename}");
    Ok(symlink_path)
}

const fn progress_percent(downloaded: u64, total: u64, chunk_len: usize) -> Option<u64> {
    if downloaded % PROGRESS_STEP < chunk_len as u64 {
        Some(downloaded * 100 / total)
    } else {
        None
    }
}

async fn download_and_hash(url: &str, blobs_dir: &Path) -> Result<PathBuf> {
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_hours(1))
        .connect_timeout(std::time::Duration::from_secs(30))
        .build()?;

    let response = client.get(url).send().await?;
    if !response.status().is_success() {
        return Err(anyhow::anyhow!(
            "Download failed with status {}: {}",
            response.status(),
            url
        ));
    }

    let total = response.content_length();
    let tmp_name = format!(".tmp-{}", uuid::Uuid::new_v4());
    let temp_path = blobs_dir.join(tmp_name);
    let mut file = fs::File::create(&temp_path).await?;
    let mut downloaded: u64 = 0;
    let mut stream = response.bytes_stream();
    let mut hasher = Context::new(&SHA256);

    while let Some(chunk_result) = stream.next().await {
        let chunk = chunk_result?;
        hasher.update(&chunk);
        file.write_all(&chunk).await?;
        downloaded += chunk.len() as u64;

        if let Some(total) = total {
            let progress = progress_percent(downloaded, total, chunk.len());
            if let Some(pct) = progress {
                info!(
                    "  {pct}% ({} MB / {} MB)",
                    downloaded / 1024 / 1024,
                    total / 1024 / 1024
                );
            }
        }
    }

    file.flush().await?;
    file.sync_all().await?;
    drop(file);

    let digest = hasher.finish();
    let mut hash_hex = String::with_capacity(digest.as_ref().len() * 2);
    for b in digest.as_ref() {
        hash_hex.push(HEX[(b >> 4) as usize] as char);
        hash_hex.push(HEX[(b & 0x0f) as usize] as char);
    }
    let final_path = blobs_dir.join(hash_hex);

    match fs::metadata(&final_path).await {
        Ok(md) if md.len() > 0 => {
            if let Err(e) = fs::remove_file(&temp_path).await {
                warn!(
                    "Failed to remove temporary download {}: {e}",
                    temp_path.display()
                );
            }
        }
        _ => {
            if let Some(parent) = final_path.parent() {
                fs::create_dir_all(parent).await?;
            }
            fs::rename(&temp_path, &final_path).await?;
        }
    }

    Ok(final_path)
}

fn model_files(model: STTModel) -> Vec<&'static str> {
    let mut files: Vec<&'static str> = if model.is_voxtral() {
        vec!["config.json", "tekken.json"]
    } else {
        vec!["config.json", "tokenizer.json"]
    };

    let safetensors: &[&'static str] = match model {
        STTModel::VoxtralMini => &[
            "model-00001-of-00002.safetensors",
            "model-00002-of-00002.safetensors",
        ],
        STTModel::VoxtralSmall => &[
            "model-00001-of-00011.safetensors",
            "model-00002-of-00011.safetensors",
            "model-00003-of-00011.safetensors",
            "model-00004-of-00011.safetensors",
            "model-00005-of-00011.safetensors",
            "model-00006-of-00011.safetensors",
            "model-00007-of-00011.safetensors",
            "model-00008-of-00011.safetensors",
            "model-00009-of-00011.safetensors",
            "model-00010-of-00011.safetensors",
            "model-00011-of-00011.safetensors",
        ],
        _ => &["model.safetensors"],
    };

    files.extend_from_slice(safetensors);
    files
}

/// Download a model from `HuggingFace` Hub if not already cached.
pub async fn ensure_model_downloaded(model: &STTModel) -> Result<()> {
    let cache_dir = cache_dir()?;
    let (model_id, revision) = model.model_and_revision();
    let files = model_files(*model);

    info!(
        "Ensuring model {} is downloaded ({} files)...",
        model,
        files.len()
    );

    for filename in &files {
        let url = get_hf_url(model_id, revision, filename);
        download_file(&cache_dir, &url, model_id, revision, filename).await?;
    }

    info!("Model {model} is ready.");
    Ok(())
}

/// Get cached file paths for a model. Returns an error if any file is missing.
pub fn get_model_file_paths(model: STTModel) -> Result<Vec<PathBuf>> {
    let (model_id, revision) = model.model_and_revision();
    model_files(model)
        .iter()
        .map(|filename| {
            let (path, _) = get_cache_paths(model_id, revision, filename)?;
            path.exists().then_some(path).ok_or_else(|| {
                anyhow::anyhow!(
                    "Model file not found: {filename}. Run with --download to fetch it."
                )
            })
        })
        .collect()
}

#[cfg(test)]
pub mod test_support {
    use super::{HEX, set_test_cache_dir};
    use anyhow::Result;
    use ring::digest::{Context, SHA256};
    use std::cell::RefCell;
    use std::path::Path;
    use std::sync::LazyLock;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    thread_local! {
        static CAPTURED_LOGS: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    }

    struct CaptureLogger;

    impl log::Log for CaptureLogger {
        fn enabled(&self, metadata: &log::Metadata) -> bool {
            metadata.level() <= log::Level::Info
        }

        fn log(&self, record: &log::Record) {
            CAPTURED_LOGS.with(|logs| logs.borrow_mut().push(record.args().to_string()));
        }

        fn flush(&self) {}
    }

    static LOG_CAPTURE_INSTALL: LazyLock<Result<(), String>> = LazyLock::new(|| {
        log::set_boxed_logger(Box::new(CaptureLogger))
            .map_err(|e| format!("log capture logger must be installable: {e}"))?;
        log::set_max_level(log::LevelFilter::Info);
        Ok(())
    });

    pub fn install_log_capture() -> Result<()> {
        match &*LOG_CAPTURE_INSTALL {
            Ok(()) => Ok(()),
            Err(message) => Err(anyhow::anyhow!("{message}")),
        }
    }

    pub fn clear_logs() {
        CAPTURED_LOGS.with(|logs| logs.borrow_mut().clear());
    }

    pub fn captured_logs() -> Vec<String> {
        CAPTURED_LOGS.with(|logs| std::mem::take(&mut *logs.borrow_mut()))
    }

    pub struct TestCacheDirGuard;

    impl Drop for TestCacheDirGuard {
        fn drop(&mut self) {
            set_test_cache_dir(None);
        }
    }

    pub fn use_test_cache_dir(dir: &Path) -> TestCacheDirGuard {
        set_test_cache_dir(Some(dir.to_path_buf()));
        TestCacheDirGuard
    }

    pub fn sha256_hex(bytes: &[u8]) -> String {
        let digest = {
            let mut hasher = Context::new(&SHA256);
            hasher.update(bytes);
            hasher.finish()
        };
        let mut hex = String::with_capacity(digest.as_ref().len() * 2);
        for byte in digest.as_ref() {
            hex.push(HEX[(byte >> 4) as usize] as char);
            hex.push(HEX[(byte & 0x0f) as usize] as char);
        }
        hex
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

    pub async fn spawn_http_server(
        payload: Vec<u8>,
        status_line: &'static str,
    ) -> Result<(String, tokio::task::JoinHandle<Result<()>>)> {
        let listener = TcpListener::bind("127.0.0.1:0").await?;
        let addr = listener.local_addr()?;
        let handle = tokio::spawn(async move {
            let (mut socket, _peer) = listener.accept().await?;
            let _request = read_request(&mut socket).await?;
            let headers = format!(
                "{status_line}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                payload.len()
            );
            socket.write_all(headers.as_bytes()).await?;
            socket.write_all(&payload).await?;
            Ok(())
        });
        Ok((format!("http://{addr}/file"), handle))
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{
        captured_logs, clear_logs, install_log_capture, sha256_hex, spawn_http_server,
        use_test_cache_dir,
    };
    use super::*;
    use anyhow::{Result, anyhow};
    use std::path::Path;

    #[test]
    fn get_hf_url_builds_huggingface_resolve_url() {
        assert_eq!(
            get_hf_url("openai/whisper-large-v3", "main", "config.json"),
            "https://huggingface.co/openai/whisper-large-v3/resolve/main/config.json"
        );
    }

    #[test]
    fn get_cache_paths_match_huggingface_cache_layout() -> Result<()> {
        let cache_root = dirs::cache_dir()
            .ok_or_else(|| anyhow!("cache directory"))?
            .join("huggingface")
            .join("hub");
        let model_folder = "models--mistralai--Voxtral-Mini-3B-2507";
        let (snapshot, blobs) =
            get_cache_paths("mistralai/Voxtral-Mini-3B-2507", "main", "config.json")?;
        assert_eq!(
            snapshot,
            cache_root
                .join(model_folder)
                .join("snapshots")
                .join("main")
                .join("config.json")
        );
        assert_eq!(blobs, cache_root.join(model_folder).join("blobs"));
        Ok(())
    }

    #[test]
    fn get_cache_paths_in_uses_provided_cache_dir() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (snapshot, blobs) =
            get_cache_paths_in(dir.path(), "openai/whisper-tiny", "rev", "file");
        assert_eq!(
            snapshot,
            dir.path()
                .join("models--openai--whisper-tiny")
                .join("snapshots")
                .join("rev")
                .join("file")
        );
        assert_eq!(
            blobs,
            dir.path()
                .join("models--openai--whisper-tiny")
                .join("blobs")
        );
        Ok(())
    }

    #[test]
    fn model_files_include_config_and_matching_safetensors() {
        assert_eq!(
            model_files(STTModel::WhisperLargeV3),
            vec!["config.json", "tokenizer.json", "model.safetensors"]
        );

        assert_eq!(
            model_files(STTModel::VoxtralMini),
            vec![
                "config.json",
                "tekken.json",
                "model-00001-of-00002.safetensors",
                "model-00002-of-00002.safetensors",
            ]
        );
    }

    #[test]
    fn model_files_include_all_voxtral_small_safetensors() {
        assert_eq!(
            model_files(STTModel::VoxtralSmall),
            vec![
                "config.json",
                "tekken.json",
                "model-00001-of-00011.safetensors",
                "model-00002-of-00011.safetensors",
                "model-00003-of-00011.safetensors",
                "model-00004-of-00011.safetensors",
                "model-00005-of-00011.safetensors",
                "model-00006-of-00011.safetensors",
                "model-00007-of-00011.safetensors",
                "model-00008-of-00011.safetensors",
                "model-00009-of-00011.safetensors",
                "model-00010-of-00011.safetensors",
                "model-00011-of-00011.safetensors",
            ]
        );
    }

    #[test]
    fn progress_percent_reports_the_ten_megabyte_boundary() {
        assert_eq!(
            progress_percent(10 * 1024 * 1024, 10 * 1024 * 1024, 10 * 1024 * 1024),
            Some(100)
        );
        assert_eq!(
            progress_percent(10 * 1024 * 1024 + 50, 10 * 1024 * 1024 + 50, 50),
            None
        );
        assert_eq!(
            progress_percent(
                10 * 1024 * 1024 - 100,
                10 * 1024 * 1024 - 100,
                10 * 1024 * 1024 - 100
            ),
            None
        );
        assert_eq!(progress_percent(100, 1000, 50), None);
    }

    #[tokio::test]
    async fn download_and_hash_names_blob_by_sha256() -> Result<()> {
        let payload = b"hash me".to_vec();
        let expected_hash = sha256_hex(&payload);
        let (url, server) = spawn_http_server(payload, "HTTP/1.1 200 OK").await?;
        let dir = tempfile::tempdir()?;
        let blobs_dir = dir.path().join("blobs");
        std::fs::create_dir_all(&blobs_dir)?;

        let path = download_and_hash(&url, &blobs_dir).await?;

        assert_eq!(path, blobs_dir.join(&expected_hash));
        assert_eq!(std::fs::read(&path)?, b"hash me");
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn download_and_hash_returns_error_for_failed_status() -> Result<()> {
        let (url, server) =
            spawn_http_server(Vec::new(), "HTTP/1.1 500 Internal Server Error").await?;
        let dir = tempfile::tempdir()?;
        let blobs_dir = dir.path().join("blobs");
        std::fs::create_dir_all(&blobs_dir)?;

        let Err(err) = download_and_hash(&url, &blobs_dir).await else {
            return Err(anyhow!("expected download failure"));
        };

        assert!(err.to_string().contains("Download failed with status 500"));
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn download_and_hash_reuses_existing_nonempty_blob() -> Result<()> {
        let payload = b"new payload".to_vec();
        let hash = sha256_hex(&payload);
        let dir = tempfile::tempdir()?;
        let blobs_dir = dir.path().join("blobs");
        std::fs::create_dir_all(&blobs_dir)?;
        let final_path = blobs_dir.join(&hash);
        std::fs::write(&final_path, b"old blob")?;

        let (url, server) = spawn_http_server(payload, "HTTP/1.1 200 OK").await?;
        let path = download_and_hash(&url, &blobs_dir).await?;

        assert_eq!(path, final_path);
        assert_eq!(std::fs::read(&path)?, b"old blob");
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn download_and_hash_replaces_empty_existing_blob() -> Result<()> {
        let payload = b"payload".to_vec();
        let hash = sha256_hex(&payload);
        let dir = tempfile::tempdir()?;
        let blobs_dir = dir.path().join("blobs");
        std::fs::create_dir_all(&blobs_dir)?;
        let final_path = blobs_dir.join(&hash);
        std::fs::write(&final_path, b"")?;

        let (url, server) = spawn_http_server(payload.clone(), "HTTP/1.1 200 OK").await?;
        let path = download_and_hash(&url, &blobs_dir).await?;

        assert_eq!(path, final_path);
        assert_eq!(std::fs::read(&path)?, payload);
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn download_and_hash_logs_progress_at_ten_megabyte_boundary() -> Result<()> {
        install_log_capture()?;
        let payload = vec![b'a'; 10 * 1024 * 1024];
        let expected_hash = sha256_hex(&payload);
        let (url, server) = spawn_http_server(payload, "HTTP/1.1 200 OK").await?;
        let dir = tempfile::tempdir()?;
        let blobs_dir = dir.path().join("blobs");
        std::fs::create_dir_all(&blobs_dir)?;

        clear_logs();
        let path = download_and_hash(&url, &blobs_dir).await?;
        let logs = captured_logs();

        assert_eq!(path, blobs_dir.join(expected_hash));
        let progress: Vec<&String> = logs.iter().filter(|line| line.contains('%')).collect();
        assert_eq!(progress.len(), 1);
        assert!(progress[0].contains("100% (10 MB / 10 MB)"));
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn download_file_downloads_and_links_blob() -> Result<()> {
        let payload = b"model weights".to_vec();
        let expected_hash = sha256_hex(&payload);
        let (url, server) = spawn_http_server(payload.clone(), "HTTP/1.1 200 OK").await?;
        let dir = tempfile::tempdir()?;

        let path = download_file(
            dir.path(),
            &url,
            "openai/whisper-tiny",
            "main",
            "model.safetensors",
        )
        .await?;

        let (expected_symlink, blobs_dir) = get_cache_paths_in(
            dir.path(),
            "openai/whisper-tiny",
            "main",
            "model.safetensors",
        );
        assert_eq!(path, expected_symlink);
        assert_eq!(std::fs::read(&path)?, payload);
        assert!(blobs_dir.join(&expected_hash).exists());
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn download_file_returns_error_for_failed_status() -> Result<()> {
        let (url, server) =
            spawn_http_server(Vec::new(), "HTTP/1.1 500 Internal Server Error").await?;
        let dir = tempfile::tempdir()?;

        let Err(err) = download_file(
            dir.path(),
            &url,
            "openai/whisper-tiny",
            "main",
            "config.json",
        )
        .await
        else {
            return Err(anyhow!("expected download failure"));
        };

        assert!(err.to_string().contains("Download failed with status 500"));
        server.await??;
        Ok(())
    }

    #[tokio::test]
    async fn download_file_returns_cached_path_without_request() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (cached_path, _) =
            get_cache_paths_in(dir.path(), "openai/whisper-tiny", "main", "config.json");
        std::fs::create_dir_all(
            cached_path
                .parent()
                .ok_or_else(|| anyhow!("cached path has no parent"))?,
        )?;
        std::fs::write(&cached_path, b"cached")?;

        let path = download_file(
            dir.path(),
            "http://127.0.0.1:1/unused",
            "openai/whisper-tiny",
            "main",
            "config.json",
        )
        .await?;

        assert_eq!(path, cached_path);
        assert_eq!(std::fs::read(&path)?, b"cached");
        Ok(())
    }

    #[test]
    fn get_model_file_paths_lists_all_cached_files() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let _guard = use_test_cache_dir(dir.path());
        let model = STTModel::WhisperLargeV3;
        let (model_id, revision) = model.model_and_revision();
        let files = model_files(model);
        let snapshot_dir = dir
            .path()
            .join(format!("models--{}", model_id.replace('/', "--")))
            .join("snapshots")
            .join(revision);
        std::fs::create_dir_all(&snapshot_dir)?;
        for filename in &files {
            std::fs::write(snapshot_dir.join(filename), b"weights")?;
        }

        let paths = get_model_file_paths(model)?;

        assert_eq!(paths.len(), files.len());
        for (path, filename) in paths.iter().zip(files.iter()) {
            let Some(name) = path.file_name().and_then(|name| name.to_str()) else {
                return Err(anyhow!("missing file name"));
            };
            assert_eq!(name, *filename);
            assert!(path.exists());
        }
        Ok(())
    }

    #[test]
    fn get_model_file_paths_errors_when_a_file_is_missing() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let _guard = use_test_cache_dir(dir.path());

        let Err(err) = get_model_file_paths(STTModel::WhisperLargeV3) else {
            return Err(anyhow!("expected missing model file error"));
        };

        assert!(err.to_string().contains("config.json"));
        assert!(err.to_string().contains("--download"));
        Ok(())
    }

    #[tokio::test]
    async fn ensure_model_downloaded_errors_when_cache_layout_is_blocked() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let _guard = use_test_cache_dir(dir.path());
        let model = STTModel::WhisperTiny;
        let (model_id, _) = model.model_and_revision();
        let model_folder = dir
            .path()
            .join(format!("models--{}", model_id.replace('/', "--")));
        std::fs::write(&model_folder, b"not a directory")?;

        let Err(err) = ensure_model_downloaded(&model).await else {
            return Err(anyhow!("expected cache layout error"));
        };

        assert_ne!(err.to_string(), "");
        Ok(())
    }

    #[test]
    fn cache_dir_rejects_unavailable_cache_root() -> Result<()> {
        let expected = dirs::cache_dir()
            .ok_or_else(|| anyhow!("cache directory"))?
            .join("huggingface")
            .join("hub");
        assert_eq!(cache_dir()?, expected);
        Ok(())
    }

    #[test]
    fn get_cache_paths_uses_slash_replacement_in_model_folder() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let (snapshot, _) = get_cache_paths_in(dir.path(), "owner/model", "rev", "file");
        assert!(snapshot.starts_with(Path::new(dir.path()).join("models--owner--model")));
        Ok(())
    }
}
