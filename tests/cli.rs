use std::process::Command;

#[test]
fn binary_without_required_model_exits_with_usage_error() {
    let output = Command::new(env!("CARGO_BIN_EXE_open-stt-server"))
        .env_remove("OPEN_STT_MODELS")
        .env_remove("OPEN_STT_PORT")
        .env_remove("OPEN_STT_DEFAULT_MODEL")
        .env_remove("OPEN_STT_FORCE_CPU")
        .env_remove("OPEN_STT_DOWNLOAD")
        .env_remove("OPEN_STT_API_KEY")
        .env_remove("RUST_LOG")
        .output()
        .unwrap();
    assert_eq!(output.status.code(), Some(2));
    let stderr = String::from_utf8(output.stderr).unwrap();
    assert!(stderr.contains("required arguments were not provided"));
}
