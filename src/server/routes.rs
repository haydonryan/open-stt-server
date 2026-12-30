use axum::{
    Json,
    body::Bytes,
    extract::{Multipart, State},
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response},
};
use log::{info, warn};
use serde::Serialize;
use serde_json::json;

use crate::audio::decode_audio_bytes;
use crate::server::state::AppState;

// ──────────────────────────────────────────────────────────────────────────────
// Auth helper
// ──────────────────────────────────────────────────────────────────────────────

fn check_auth(state: &AppState, headers: &HeaderMap) -> Result<(), impl IntoResponse> {
    let Some(ref expected_key) = state.api_key else {
        return Ok(());
    };

    let provided = headers
        .get("Authorization")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.strip_prefix("Bearer "));

    if provided == Some(expected_key.as_str()) {
        Ok(())
    } else {
        Err((
            StatusCode::UNAUTHORIZED,
            Json(
                json!({"error": {"message": "Invalid or missing API key", "type": "authentication_error"}}),
            ),
        ))
    }
}

fn api_error(status: StatusCode, message: impl std::fmt::Display, error_type: &str) -> Response {
    (
        status,
        Json(json!({"error": {"message": message.to_string(), "type": error_type}})),
    )
        .into_response()
}

// ──────────────────────────────────────────────────────────────────────────────
// POST /v1/audio/transcriptions
// ──────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Serialize)]
pub struct TranscriptionResponse {
    pub text: String,
}

struct TranscriptionRequest {
    audio_bytes: Bytes,
    model_name: Option<String>,
    response_format: String,
}

async fn parse_transcription_request(
    mut multipart: Multipart,
) -> Result<TranscriptionRequest, Response> {
    let mut audio_bytes: Option<Bytes> = None;
    let mut model_name: Option<String> = None;
    let mut response_format = "json".to_string();

    // Parse multipart fields
    loop {
        match multipart.next_field().await {
            Ok(Some(field)) => {
                let name = field.name().unwrap_or("").to_string();
                match name.as_str() {
                    "file" => match field.bytes().await {
                        Ok(b) => audio_bytes = Some(b),
                        Err(e) => {
                            return Err(api_error(
                                StatusCode::BAD_REQUEST,
                                format!("Failed to read audio file: {e}"),
                                "invalid_request_error",
                            ));
                        }
                    },
                    "model" => {
                        if let Ok(v) = field.text().await {
                            model_name = Some(v);
                        }
                    }
                    "response_format" => {
                        if let Ok(v) = field.text().await {
                            response_format = v;
                        }
                    }
                    // Accept but ignore: language, prompt, temperature
                    _ => {
                        if let Err(e) = field.bytes().await {
                            warn!("Failed to read ignored multipart field: {e}");
                        }
                    }
                }
            }
            Ok(None) => break,
            Err(e) => {
                return Err(api_error(
                    StatusCode::BAD_REQUEST,
                    format!("Multipart error: {e}"),
                    "invalid_request_error",
                ));
            }
        }
    }

    let Some(audio_bytes) = audio_bytes else {
        return Err(api_error(
            StatusCode::BAD_REQUEST,
            "Missing required field: file",
            "invalid_request_error",
        ));
    };

    Ok(TranscriptionRequest {
        audio_bytes,
        model_name,
        response_format,
    })
}

/// OpenAI-compatible transcription endpoint.
///
/// Accepts multipart/form-data with fields:
/// - `file`            – audio file (required)
/// - `model`           – model name (optional, uses default if absent)
/// - `language`        – language hint (accepted but not used yet)
/// - `prompt`          – initial prompt (accepted but not used yet)
/// - `response_format` – "json" | "text" (default: "json")
/// - `temperature`     – float (accepted but not used yet)
pub async fn transcribe(
    State(state): State<AppState>,
    headers: HeaderMap,
    multipart: Multipart,
) -> impl IntoResponse {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }

    let request = match parse_transcription_request(multipart).await {
        Ok(request) => request,
        Err(response) => return response,
    };

    // Resolve model
    let shared_model = if let Some(m) = state.resolve_model(request.model_name.as_deref()) {
        m.clone()
    } else {
        let requested = request.model_name.as_deref().unwrap_or("<default>");
        let available = state.model_names().join(", ");
        warn!("Requested model '{requested}' is not loaded. Loaded: {available}");
        return api_error(
            StatusCode::BAD_REQUEST,
            format!("Model '{requested}' is not loaded. Available: {available}"),
            "invalid_request_error",
        );
    };

    // Decode audio
    let (pcm, sample_rate) = match decode_audio_bytes(&request.audio_bytes) {
        Ok(v) => v,
        Err(e) => {
            return api_error(
                StatusCode::BAD_REQUEST,
                format!("Failed to decode audio: {e}"),
                "invalid_request_error",
            );
        }
    };

    info!(
        "Transcribing {} samples @ {}Hz with model '{}'",
        pcm.len(),
        sample_rate,
        request
            .model_name
            .as_deref()
            .unwrap_or(&state.default_model)
    );

    // Run inference (blocking, inside spawn_blocking to avoid blocking the async runtime)
    let text = match tokio::task::spawn_blocking(move || {
        let mut guard = shared_model.blocking_lock();
        guard.transcribe(&pcm, sample_rate)
    })
    .await
    {
        Ok(Ok(t)) => t,
        Ok(Err(e)) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Transcription failed: {e}"),
                "server_error",
            );
        }
        Err(e) => {
            return api_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("Task panicked: {e}"),
                "server_error",
            );
        }
    };

    match request.response_format.as_str() {
        "text" => (StatusCode::OK, text).into_response(),
        _ => (StatusCode::OK, Json(TranscriptionResponse { text })).into_response(),
    }
}

// ──────────────────────────────────────────────────────────────────────────────
// GET /v1/models
// ──────────────────────────────────────────────────────────────────────────────

#[derive(Serialize)]
struct ModelObject {
    id: String,
    object: &'static str,
    owned_by: &'static str,
}

#[derive(Serialize)]
struct ModelsResponse {
    object: &'static str,
    data: Vec<ModelObject>,
}

pub async fn list_models(State(state): State<AppState>, headers: HeaderMap) -> impl IntoResponse {
    if let Err(e) = check_auth(&state, &headers) {
        return e.into_response();
    }

    let data: Vec<ModelObject> = state
        .model_names()
        .into_iter()
        .map(|id| ModelObject {
            id: id.to_string(),
            object: "model",
            owned_by: "open-stt-server",
        })
        .collect();

    Json(ModelsResponse {
        object: "list",
        data,
    })
    .into_response()
}

// ──────────────────────────────────────────────────────────────────────────────
// GET /health
// ──────────────────────────────────────────────────────────────────────────────

pub async fn health() -> impl IntoResponse {
    Json(json!({"status": "ok"}))
}

#[cfg(test)]
mod tests {
    use super::*;
    use anyhow::{Result, anyhow};
    use axum::extract::FromRequest;
    use axum::http::HeaderValue;
    use std::collections::HashMap;
    use std::sync::Arc;

    fn state_with_key(api_key: Option<&str>) -> AppState {
        let models: HashMap<String, crate::models::SharedModel> = HashMap::new();
        AppState {
            models: Arc::new(models),
            default_model: "whisper-tiny".to_string(),
            api_key: api_key.map(std::string::ToString::to_string),
        }
    }

    #[test]
    fn check_auth_allows_when_no_key_configured() {
        let state = state_with_key(None);
        let headers = HeaderMap::new();

        assert!(check_auth(&state, &headers).is_ok());
    }

    #[test]
    fn check_auth_rejects_missing_or_invalid_key() -> Result<()> {
        let state = state_with_key(Some("secret"));
        let headers = HeaderMap::new();

        let Err(err_response) = check_auth(&state, &headers) else {
            return Err(anyhow!("missing key should be rejected"));
        };
        let response = err_response.into_response();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);

        let mut headers = HeaderMap::new();
        headers.insert("Authorization", HeaderValue::from_static("Bearer wrong"));
        let Err(err_response) = check_auth(&state, &headers) else {
            return Err(anyhow!("invalid key should be rejected"));
        };
        let response = err_response.into_response();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        Ok(())
    }

    #[test]
    fn check_auth_accepts_valid_key() {
        let state = state_with_key(Some("secret"));
        let mut headers = HeaderMap::new();
        headers.insert("Authorization", HeaderValue::from_static("Bearer secret"));

        assert!(check_auth(&state, &headers).is_ok());
    }

    fn stub_model(outcome: crate::models::TestModelOutcome) -> crate::models::SharedModel {
        Arc::new(tokio::sync::Mutex::new(
            crate::models::ModelInstance::TestStub(outcome),
        ))
    }

    fn state_with_models(
        default_model: &str,
        models: &[(&str, crate::models::TestModelOutcome)],
    ) -> AppState {
        let models: HashMap<String, crate::models::SharedModel> = models
            .iter()
            .map(|(name, outcome)| ((*name).to_string(), stub_model(outcome.clone())))
            .collect();
        AppState {
            models: Arc::new(models),
            default_model: default_model.to_string(),
            api_key: None,
        }
    }

    fn wav_bytes() -> Result<Vec<u8>> {
        const SAMPLE_RATE: u32 = 16000;
        const SAMPLE_COUNT: u32 = 4;
        const BITS_PER_SAMPLE: u16 = 16;
        let channels: u16 = 1;
        let block_align = channels * BITS_PER_SAMPLE / 8;
        let byte_rate = SAMPLE_RATE * u32::from(block_align);
        let data_size = SAMPLE_COUNT * u32::from(block_align);

        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_size).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
        wav.extend_from_slice(&byte_rate.to_le_bytes());
        wav.extend_from_slice(&block_align.to_le_bytes());
        wav.extend_from_slice(&BITS_PER_SAMPLE.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_size.to_le_bytes());
        wav.extend(vec![0u8; usize::try_from(data_size)?]);
        Ok(wav)
    }

    const BOUNDARY: &str = "test-boundary";

    fn multipart_body(fields: &[(&str, &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        for (name, value) in fields {
            body.extend_from_slice(b"--");
            body.extend_from_slice(BOUNDARY.as_bytes());
            body.extend_from_slice(b"\r\nContent-Disposition: form-data; name=\"");
            body.extend_from_slice(name.as_bytes());
            body.extend_from_slice(b"\"\r\n\r\n");
            body.extend_from_slice(value);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(b"--");
        body.extend_from_slice(BOUNDARY.as_bytes());
        body.extend_from_slice(b"--\r\n");
        body
    }

    async fn multipart(fields: &[(&str, &[u8])]) -> Result<Multipart> {
        let request = axum::http::Request::builder()
            .header(
                "content-type",
                format!("multipart/form-data; boundary={BOUNDARY}"),
            )
            .body(axum::body::Body::from(multipart_body(fields)))
            .map_err(|e| anyhow!("failed to build multipart request: {e}"))?;
        Multipart::from_request(request, &())
            .await
            .map_err(|e| anyhow!("failed to parse multipart request: {e:?}"))
    }

    async fn json_body(response: Response) -> Result<serde_json::Value> {
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .map_err(|e| anyhow!("failed to read response body: {e}"))?;
        Ok(serde_json::from_slice(&bytes)?)
    }

    #[tokio::test]
    async fn api_error_maps_status_message_and_type() -> Result<()> {
        let response = api_error(
            StatusCode::BAD_REQUEST,
            "bad request",
            "invalid_request_error",
        );
        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = json_body(response).await?;
        assert_eq!(body["error"]["message"], "bad request");
        assert_eq!(body["error"]["type"], "invalid_request_error");
        Ok(())
    }

    #[tokio::test]
    async fn transcribe_accepts_file_field_and_returns_json_text() -> Result<()> {
        let state = state_with_models(
            "whisper-tiny",
            &[(
                "whisper-tiny",
                crate::models::TestModelOutcome::Transcript("hello".to_string()),
            )],
        );
        let wav = wav_bytes()?;
        let multipart = multipart(&[("file", wav.as_slice())]).await?;
        let response = transcribe(State(state), HeaderMap::new(), multipart)
            .await
            .into_response();

        assert_eq!(response.status(), StatusCode::OK);
        let body = json_body(response).await?;
        assert_eq!(body["text"], "hello");
        Ok(())
    }

    #[tokio::test]
    async fn transcribe_text_response_format_returns_plain_text() -> Result<()> {
        let state = state_with_models(
            "whisper-tiny",
            &[(
                "whisper-tiny",
                crate::models::TestModelOutcome::Transcript("hello".to_string()),
            )],
        );
        let wav = wav_bytes()?;
        let multipart =
            multipart(&[("file", wav.as_slice()), ("response_format", &b"text"[..])]).await?;
        let response = transcribe(State(state), HeaderMap::new(), multipart)
            .await
            .into_response();

        assert_eq!(response.status(), StatusCode::OK);
        let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .map_err(|e| anyhow!("failed to read response body: {e}"))?;
        assert_eq!(bytes.as_ref(), b"hello");
        Ok(())
    }

    #[tokio::test]
    async fn transcribe_rejects_unloaded_model() -> Result<()> {
        let state = state_with_models(
            "whisper-tiny",
            &[(
                "whisper-tiny",
                crate::models::TestModelOutcome::Transcript("hello".to_string()),
            )],
        );
        let wav = wav_bytes()?;
        let multipart =
            multipart(&[("file", wav.as_slice()), ("model", &b"whisper-base"[..])]).await?;
        let response = transcribe(State(state), HeaderMap::new(), multipart)
            .await
            .into_response();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = json_body(response).await?;
        assert_eq!(
            body["error"]["message"],
            "Model 'whisper-base' is not loaded. Available: whisper-tiny"
        );
        assert_eq!(body["error"]["type"], "invalid_request_error");
        Ok(())
    }

    #[tokio::test]
    async fn transcribe_rejects_missing_file_field() -> Result<()> {
        let state = state_with_models(
            "whisper-tiny",
            &[(
                "whisper-tiny",
                crate::models::TestModelOutcome::Transcript("hello".to_string()),
            )],
        );
        let multipart = multipart(&[("model", &b"whisper-tiny"[..])]).await?;
        let response = transcribe(State(state), HeaderMap::new(), multipart)
            .await
            .into_response();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = json_body(response).await?;
        assert_eq!(body["error"]["message"], "Missing required field: file");
        Ok(())
    }

    #[tokio::test]
    async fn transcribe_rejects_undecodable_audio() -> Result<()> {
        let state = state_with_models(
            "whisper-tiny",
            &[(
                "whisper-tiny",
                crate::models::TestModelOutcome::Transcript("hello".to_string()),
            )],
        );
        let multipart = multipart(&[("file", &b"not audio"[..])]).await?;
        let response = transcribe(State(state), HeaderMap::new(), multipart)
            .await
            .into_response();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = json_body(response).await?;
        let Some(message) = body["error"]["message"].as_str() else {
            return Err(anyhow!("expected string error message"));
        };
        assert!(message.starts_with("Failed to decode audio: "));
        Ok(())
    }

    #[tokio::test]
    async fn transcribe_reports_model_failure_as_server_error() -> Result<()> {
        let state = state_with_models(
            "whisper-tiny",
            &[(
                "whisper-tiny",
                crate::models::TestModelOutcome::Failure("model exploded".to_string()),
            )],
        );
        let wav = wav_bytes()?;
        let multipart = multipart(&[("file", wav.as_slice())]).await?;
        let response = transcribe(State(state), HeaderMap::new(), multipart)
            .await
            .into_response();

        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = json_body(response).await?;
        assert_eq!(
            body["error"]["message"],
            "Transcription failed: model exploded"
        );
        assert_eq!(body["error"]["type"], "server_error");
        Ok(())
    }

    #[tokio::test]
    async fn transcribe_reports_task_panic_as_server_error() -> Result<()> {
        let state = state_with_models(
            "whisper-tiny",
            &[("whisper-tiny", crate::models::TestModelOutcome::Panic)],
        );
        let wav = wav_bytes()?;
        let multipart = multipart(&[("file", wav.as_slice())]).await?;
        let response = transcribe(State(state), HeaderMap::new(), multipart)
            .await
            .into_response();

        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        let body = json_body(response).await?;
        let Some(message) = body["error"]["message"].as_str() else {
            return Err(anyhow!("expected string error message"));
        };
        assert!(message.starts_with("Task panicked: "));
        assert_eq!(body["error"]["type"], "server_error");
        Ok(())
    }

    #[tokio::test]
    async fn transcribe_rejects_malformed_multipart() -> Result<()> {
        let state = state_with_models(
            "whisper-tiny",
            &[(
                "whisper-tiny",
                crate::models::TestModelOutcome::Transcript("hello".to_string()),
            )],
        );
        let request = axum::http::Request::builder()
            .header(
                "content-type",
                format!("multipart/form-data; boundary={BOUNDARY}"),
            )
            .body(axum::body::Body::from(
                "--test-boundary\r\nnot-a-header\r\n\r\n",
            ))
            .map_err(|e| anyhow!("failed to build malformed multipart request: {e}"))?;
        let multipart = Multipart::from_request(request, &())
            .await
            .map_err(|e| anyhow!("failed to parse malformed multipart request: {e:?}"))?;
        let response = transcribe(State(state), HeaderMap::new(), multipart)
            .await
            .into_response();

        assert_eq!(response.status(), StatusCode::BAD_REQUEST);
        let body = json_body(response).await?;
        let Some(message) = body["error"]["message"].as_str() else {
            return Err(anyhow!("expected string error message"));
        };
        assert!(message.starts_with("Multipart error: "));
        Ok(())
    }
}
