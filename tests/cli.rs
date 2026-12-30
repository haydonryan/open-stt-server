use anyhow::Result;
use std::process::Command;

// Entrypoint behavior: without --model the binary exits 2 with a usage error,
// which also kills mutants that replace `main` with `Ok(())`.
#[test]
fn binary_without_required_model_exits_with_usage_error() -> Result<()> {
    let output = Command::new(env!("CARGO_BIN_EXE_open-stt-server"))
        .env_remove("OPEN_STT_MODELS")
        .env_remove("OPEN_STT_PORT")
        .env_remove("OPEN_STT_DEFAULT_MODEL")
        .env_remove("OPEN_STT_FORCE_CPU")
        .env_remove("OPEN_STT_DOWNLOAD")
        .env_remove("OPEN_STT_API_KEY")
        .env_remove("RUST_LOG")
        .output()?;
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr)?;
    assert!(stderr.contains("required arguments were not provided"));
    Ok(())
}

#[test]
fn binary_with_invalid_open_stt_models_exits_with_usage_error() -> Result<()> {
    let output = Command::new(env!("CARGO_BIN_EXE_open-stt-server"))
        .env("OPEN_STT_MODELS", "whisper-ultra")
        .env_remove("OPEN_STT_PORT")
        .env_remove("OPEN_STT_DEFAULT_MODEL")
        .env_remove("OPEN_STT_FORCE_CPU")
        .env_remove("OPEN_STT_DOWNLOAD")
        .env_remove("OPEN_STT_API_KEY")
        .env_remove("RUST_LOG")
        .output()?;
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr)?;
    assert!(stderr.contains("invalid value in OPEN_STT_MODELS"));
    Ok(())
}
