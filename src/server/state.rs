use std::collections::HashMap;
use std::sync::Arc;

use crate::models::SharedModel;
use crate::models::stt_model::STTModel;

#[derive(Clone)]
pub struct AppState {
    /// Loaded models keyed by their string name.
    pub models: Arc<HashMap<String, SharedModel>>,
    /// Name of the default model.
    pub default_model: String,
    /// Optional API key for authentication.
    pub api_key: Option<String>,
}

impl AppState {
    pub fn new(
        models: HashMap<STTModel, SharedModel>,
        default_model: STTModel,
        api_key: Option<String>,
    ) -> Self {
        let models_str: HashMap<String, SharedModel> = models
            .into_iter()
            .map(|(k, v)| (k.to_string(), v))
            .collect();

        Self {
            models: Arc::new(models_str),
            default_model: default_model.to_string(),
            api_key,
        }
    }

    /// Resolve a model by name, falling back to the default.
    pub fn resolve_model(&self, requested: Option<&str>) -> Option<&SharedModel> {
        let name = requested.unwrap_or(&self.default_model);
        // Try exact match first, then try parsing the name to handle aliases
        if let Some(m) = self.models.get(name) {
            return Some(m);
        }
        // Try alias resolution via STTModel::from_str
        if let Ok(parsed) = name.parse::<STTModel>() {
            return self.models.get(parsed.as_str());
        }
        None
    }

    /// List all loaded model names.
    pub fn model_names(&self) -> Vec<&str> {
        let mut names: Vec<&str> = self.models.keys().map(String::as_str).collect();
        names.sort_unstable();
        names
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::{ModelInstance, TestModelOutcome};
    use anyhow::{Result, anyhow};
    use tokio::sync::Mutex;

    fn stub_model() -> SharedModel {
        Arc::new(Mutex::new(ModelInstance::TestStub(
            TestModelOutcome::Transcript("stub".to_string()),
        )))
    }

    fn state_with(models: &[&str], default_model: &str) -> AppState {
        let models: HashMap<String, SharedModel> = models
            .iter()
            .map(|name| ((*name).to_string(), stub_model()))
            .collect();
        AppState {
            models: Arc::new(models),
            default_model: default_model.to_string(),
            api_key: None,
        }
    }

    #[test]
    fn resolve_model_defaults_when_none_requested() -> Result<()> {
        let state = state_with(&["whisper-tiny", "whisper-base"], "whisper-base");
        let resolved = state
            .resolve_model(None)
            .ok_or_else(|| anyhow!("default model should resolve"))?;
        let stored = state
            .models
            .get("whisper-base")
            .ok_or_else(|| anyhow!("default model stored"))?;
        assert!(Arc::ptr_eq(resolved, stored));
        Ok(())
    }

    #[test]
    fn resolve_model_uses_exact_match() -> Result<()> {
        let state = state_with(&["whisper-tiny", "whisper-base"], "whisper-base");
        let resolved = state
            .resolve_model(Some("whisper-tiny"))
            .ok_or_else(|| anyhow!("exact name should resolve"))?;
        let stored = state
            .models
            .get("whisper-tiny")
            .ok_or_else(|| anyhow!("model stored"))?;
        assert!(Arc::ptr_eq(resolved, stored));
        Ok(())
    }

    #[test]
    fn resolve_model_resolves_openai_alias() -> Result<()> {
        let state = state_with(&["whisper-tiny"], "whisper-tiny");
        let resolved = state
            .resolve_model(Some("whisper-1"))
            .ok_or_else(|| anyhow!("alias should resolve"))?;
        let stored = state
            .models
            .get("whisper-tiny")
            .ok_or_else(|| anyhow!("model stored"))?;
        assert!(Arc::ptr_eq(resolved, stored));
        Ok(())
    }

    #[test]
    fn resolve_model_returns_none_for_unknown_name() {
        let state = state_with(&["whisper-tiny"], "whisper-tiny");
        assert!(state.resolve_model(Some("whisper-ultra")).is_none());
    }

    #[test]
    fn resolve_model_returns_none_when_default_is_not_loaded() {
        let state = state_with(&["whisper-tiny"], "whisper-base");
        assert!(state.resolve_model(None).is_none());
    }

    #[test]
    fn model_names_are_sorted() {
        let state = state_with(
            &["whisper-small", "whisper-tiny", "whisper-base"],
            "whisper-tiny",
        );
        assert_eq!(
            state.model_names(),
            vec!["whisper-base", "whisper-small", "whisper-tiny"]
        );
    }
}
