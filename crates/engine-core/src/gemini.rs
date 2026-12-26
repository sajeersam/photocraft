//! Built-in Google Gemini Images API plug-in client and credential store.
//!
//! Powers **Generative Fill** (`edit.generativeFill`) and **Generative Expand**
//! (`edit.generativeExpand`) through Google's Gemini `generateContent` REST API
//! (`/v1beta/models/{model}:generateContent`) with multimodal image + mask inputs and
//! `responseModalities: ["TEXT", "IMAGE"]`.
//!
//! Credentials live in a dedicated per-user config file (`gemini_plugin.json`, `0o600` on Unix)
//! separate from `Preferences`, so API keys never leak into exported preferences, logs, or MCP
//! dumps.

use std::sync::{OnceLock, RwLock};

use base64::Engine as _;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::chatgpt::{self, ConnectionStatus, DecodedImage};

/// Default Google Gemini REST API base URL.
pub const DEFAULT_BASE_URL: &str = "https://generativelanguage.googleapis.com/v1beta";

/// Default Gemini image editing model.
pub const DEFAULT_MODEL: &str = "gemini-3.1-flash-image";

/// Built-in Gemini image generation & editing models offered in the settings UI.
pub const MODELS: &[&str] = &["gemini-3.1-flash-image", "gemini-3-pro-image", "gemini-nano-banana-3", "gemini-2.5-flash-image"];

/// Supported output resolution presets for Gemini 3+ image models.
pub const IMAGE_SIZES: &[&str] = &["auto", "1K", "2K", "4K"];

/// Supported Gemini aspect ratios `(label, ratio)`.
const ASPECT_RATIOS: &[(&str, f64)] = &[
    ("1:1", 1.0),
    ("3:2", 1.5),
    ("2:3", 2.0 / 3.0),
    ("4:3", 4.0 / 3.0),
    ("3:4", 0.75),
    ("4:5", 0.8),
    ("5:4", 1.25),
    ("16:9", 16.0 / 9.0),
    ("9:16", 9.0 / 16.0),
    ("21:9", 21.0 / 9.0),
];

/// Persistent configuration for the built-in Google Gemini image plug-in.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct GeminiConfig {
    /// Google AI Studio / Gemini API key (`AIza...`). Stored privately on disk; never returned verbatim.
    #[serde(default)]
    pub api_key: String,
    /// Gemini REST API base URL (default: `https://generativelanguage.googleapis.com/v1beta`).
    #[serde(default = "default_base_url")]
    pub base_url: String,
    /// Image editing model (default: `gemini-3.1-flash-image`).
    #[serde(default = "default_model")]
    pub model: String,
    /// Output resolution (`auto`, `1K`, `2K`, `4K`) for Gemini 3+ image models.
    #[serde(default = "default_image_size")]
    pub image_size: String,
    /// Number of variations to generate (`1..=4`).
    #[serde(default = "default_variations")]
    pub variations: u8,
}

fn default_base_url() -> String {
    DEFAULT_BASE_URL.to_string()
}

fn default_model() -> String {
    DEFAULT_MODEL.to_string()
}

fn default_image_size() -> String {
    "1K".to_string()
}

fn default_variations() -> u8 {
    2
}

impl Default for GeminiConfig {
    fn default() -> Self {
        Self {
            api_key: String::new(),
            base_url: default_base_url(),
            model: default_model(),
            image_size: default_image_size(),
            variations: default_variations(),
        }
    }
}

impl GeminiConfig {
    /// Returns the trimmed saved API key, falling back to `GEMINI_API_KEY` or `GOOGLE_API_KEY`.
    pub fn effective_api_key(&self) -> Option<String> {
        let saved = self.api_key.trim();
        if !saved.is_empty() {
            return Some(saved.to_string());
        }
        for env_name in ["GEMINI_API_KEY", "GOOGLE_API_KEY"] {
            if let Ok(val) = std::env::var(env_name) {
                let trimmed = val.trim();
                if !trimmed.is_empty() {
                    return Some(trimmed.to_string());
                }
            }
        }
        None
    }

    /// Whether a usable Gemini API key is configured.
    pub fn is_logged_in(&self) -> bool {
        self.effective_api_key().is_some()
    }

    /// Whether the active key comes from an environment variable rather than saved config.
    pub fn using_env_key(&self) -> bool {
        self.api_key.trim().is_empty() && self.effective_api_key().is_some()
    }

    /// Normalizes fields and clamps values into valid ranges.
    pub fn sanitized(mut self) -> Self {
        self.api_key = self.api_key.trim().to_string();
        self.base_url = self.base_url.trim().trim_end_matches('/').to_string();
        if self.base_url.is_empty() {
            self.base_url = default_base_url();
        }
        self.model = self.model.trim().strip_prefix("models/").unwrap_or(self.model.trim()).to_string();
        if self.model.is_empty() {
            self.model = default_model();
        }
        let sz = self.image_size.trim();
        self.image_size = match sz.to_ascii_uppercase().as_str() {
            "AUTO" | "" => "auto".to_string(),
            "1K" => "1K".to_string(),
            "2K" => "2K".to_string(),
            "4K" => "4K".to_string(),
            _ => default_image_size(),
        };
        self.variations = self.variations.clamp(chatgpt::MIN_VARIATIONS, chatgpt::MAX_VARIATIONS);
        self
    }

    /// Safe JSON summary that masks the API key so secrets are never leaked.
    pub fn public_json(&self) -> Value {
        let effective = self.effective_api_key();
        json!({
            "loggedIn": effective.is_some(),
            "usingEnvKey": self.using_env_key(),
            "maskedKey": effective.as_deref().map(chatgpt::mask_api_key),
            "baseUrl": self.base_url,
            "model": self.model,
            "imageSize": self.image_size,
            "variations": self.variations,
        })
    }
}

/// Parameters for a Gemini image editing (`generateContent`) request.
#[derive(Clone, Debug)]
pub struct GeminiEditRequest {
    pub image_png: Vec<u8>,
    pub mask_bw_png: Vec<u8>,
    pub prompt: String,
    pub model: String,
    pub image_size: String,
    pub aspect_ratio: String,
    pub variations: u8,
    pub is_expand: bool,
}

static STORE: OnceLock<RwLock<GeminiConfig>> = OnceLock::new();

fn store() -> &'static RwLock<GeminiConfig> {
    STORE.get_or_init(|| RwLock::new(load_from_disk().unwrap_or_default().sanitized()))
}

/// Returns the current Gemini plug-in configuration.
pub fn config() -> GeminiConfig {
    store().read().map(|g| g.clone()).unwrap_or_default()
}

/// Updates the Gemini plug-in configuration in memory and (optionally) persists it on disk.
pub fn set_config(next: GeminiConfig, persist: bool) -> Result<GeminiConfig, String> {
    let clean = next.sanitized();
    if let Ok(mut guard) = store().write() {
        *guard = clean.clone();
    }
    if persist {
        save_to_disk(&clean)?;
    }
    Ok(clean)
}

/// Clears the saved Gemini API key (signs out) while preserving model preferences.
pub fn logout(persist: bool) -> Result<GeminiConfig, String> {
    let mut cfg = config();
    cfg.api_key.clear();
    set_config(cfg, persist)
}

/// Whether the user has a Gemini API key configured.
pub fn is_logged_in() -> bool {
    config().is_logged_in()
}

#[cfg(not(target_arch = "wasm32"))]
fn config_file_path() -> Option<std::path::PathBuf> {
    dirs::config_dir().map(|dir| dir.join("photocraft").join("gemini_plugin.json"))
}

#[cfg(not(target_arch = "wasm32"))]
fn load_from_disk() -> Option<GeminiConfig> {
    let path = config_file_path()?;
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

#[cfg(target_arch = "wasm32")]
fn load_from_disk() -> Option<GeminiConfig> {
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn save_to_disk(cfg: &GeminiConfig) -> Result<(), String> {
    let Some(path) = config_file_path() else {
        return Err("Could not locate OS config directory for Gemini plug-in settings.".into());
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Failed to create config directory: {e}"))?;
    }
    let body = serde_json::to_string_pretty(cfg).map_err(|e| format!("Failed to serialize Gemini config: {e}"))?;
    std::fs::write(&path, body).map_err(|e| format!("Failed to write Gemini config: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn save_to_disk(_cfg: &GeminiConfig) -> Result<(), String> {
    Ok(())
}

/// Picks the closest Gemini-supported aspect ratio label for `(width, height)`.
pub fn pick_aspect_ratio(width: u32, height: u32) -> &'static str {
    let target = f64::from(width.max(1)) / f64::from(height.max(1));
    let mut best = "1:1";
    let mut best_diff = f64::INFINITY;
    for &(label, ratio) in ASPECT_RATIOS {
        let diff = (target - ratio).abs();
        if diff < best_diff {
            best_diff = diff;
            best = label;
        }
    }
    best
}

/// Encodes an RGBA mask where `alpha == 0` means edit into an opaque white-on-black mask PNG
/// (white = region to fill/expand, black = region to preserve) for Gemini multimodal editing.
pub fn encode_bw_mask_png(width: u32, height: u32, openai_mask_rgba: &[u8]) -> Result<Vec<u8>, String> {
    let count = (width as usize).saturating_mul(height as usize);
    let mut bw = Vec::with_capacity(count * 4);
    for idx in 0..count {
        let a = openai_mask_rgba.get(idx * 4 + 3).copied().unwrap_or(255);
        let v = if a < 128 { 255u8 } else { 0u8 };
        bw.extend_from_slice(&[v, v, v, 255]);
    }
    chatgpt::encode_rgba_png(width, height, &bw)
}

/// Builds the JSON body for `POST /v1beta/models/{model}:generateContent`.
pub fn build_generate_content_body(req: &GeminiEditRequest) -> Value {
    let b64 = base64::engine::general_purpose::STANDARD;
    let img_b64 = b64.encode(&req.image_png);
    let mask_b64 = b64.encode(&req.mask_bw_png);

    let mode_instruction = if req.is_expand {
        "Task: Generative Expand (outpainting). Image 1 is the photo placed on an expanded canvas. Image 2 is the edit mask where WHITE marks the newly expanded borders to generate and BLACK marks the original photo that must stay untouched. Keep the original photo's exact framing, alignment, colors, and details, and seamlessly outpaint only the WHITE region."
    } else {
        "Task: Generative Fill (inpainting). Image 1 is the source image. Image 2 is the edit mask where WHITE marks the selected region to edit/fill and BLACK marks the regions that must stay completely unchanged. Keep the exact same framing, camera angle, lighting, and unmasked pixels, and seamlessly generate only inside the WHITE region."
    };
    let instruction = format!("{mode_instruction}\n\nUser prompt: {}", req.prompt);

    let mut image_config = serde_json::Map::new();
    if !req.aspect_ratio.is_empty() {
        image_config.insert("aspectRatio".into(), json!(req.aspect_ratio));
    }
    // `gemini-2.5-flash-image` only takes aspectRatio; Gemini 3+ models also accept `imageSize`.
    if !req.model.eq_ignore_ascii_case("gemini-2.5-flash-image") && !req.image_size.is_empty() && !req.image_size.eq_ignore_ascii_case("auto") {
        image_config.insert("imageSize".into(), json!(req.image_size));
    }

    let mut gen_config = serde_json::Map::new();
    gen_config.insert("responseModalities".into(), json!(["TEXT", "IMAGE"]));
    if !image_config.is_empty() {
        gen_config.insert("imageConfig".into(), Value::Object(image_config));
    }

    json!({
        "contents": [{
            "role": "user",
            "parts": [
                {"text": instruction},
                {"inlineData": {"mimeType": "image/png", "data": img_b64}},
                {"inlineData": {"mimeType": "image/png", "data": mask_b64}}
            ]
        }],
        "generationConfig": Value::Object(gen_config),
    })
}

/// Extracts a concise human-readable error message from a Gemini JSON error body.
pub fn parse_gemini_error(status: u16, body: &str) -> String {
    if let Ok(val) = serde_json::from_str::<Value>(body)
        && let Some(msg) = val.pointer("/error/message").and_then(Value::as_str)
        && !msg.trim().is_empty()
    {
        return format!("Gemini API error (HTTP {status}): {}", msg.trim());
    }
    match status {
        400 => "Gemini API bad request (HTTP 400): please check the selected model name and request parameters.".into(),
        401 | 403 => "Gemini authentication failed (HTTP 401/403): please check your Gemini API key in Gemini AI Settings.".into(),
        429 => "Gemini API rate limit or quota exceeded (HTTP 429): please check your Google AI Studio quota.".into(),
        _ => {
            let snippet: String = body.trim().chars().take(240).collect();
            if snippet.is_empty() {
                format!("Gemini API request failed with HTTP {status}.")
            } else {
                format!("Gemini API error (HTTP {status}): {snippet}")
            }
        }
    }
}

/// Extracts all inline generated images from a Gemini `generateContent` JSON response.
pub fn extract_response_images(parsed: &Value) -> Result<Vec<DecodedImage>, String> {
    let candidates = parsed.get("candidates").and_then(Value::as_array).ok_or_else(|| {
        if let Some(reason) = parsed.pointer("/promptFeedback/blockReason").and_then(Value::as_str) {
            format!("Gemini blocked the prompt ({reason}).")
        } else {
            "Gemini response contained no candidates.".into()
        }
    })?;

    let mut out = Vec::new();
    let mut blocked_reason: Option<String> = None;
    for cand in candidates {
        if let Some(reason) = cand.get("finishReason").and_then(Value::as_str)
            && matches!(reason, "SAFETY" | "IMAGE_SAFETY" | "RECITATION" | "PROHIBITED_CONTENT" | "BLOCKLIST")
        {
            blocked_reason = Some(reason.to_string());
        }
        let Some(parts) = cand.pointer("/content/parts").and_then(Value::as_array) else { continue };
        for part in parts {
            let inline = part.get("inlineData").or_else(|| part.get("inline_data"));
            if let Some(data_str) = inline.and_then(|d| d.get("data")).and_then(Value::as_str) {
                let bytes = base64::engine::general_purpose::STANDARD
                    .decode(data_str.trim())
                    .map_err(|e| format!("Failed to decode base64 image from Gemini: {e}"))?;
                out.push(chatgpt::decode_api_image(&bytes)?);
            }
        }
    }

    if out.is_empty() {
        if let Some(reason) = blocked_reason {
            return Err(format!("Gemini did not return an image (finishReason: {reason})."));
        }
        return Err("Gemini response did not include an output image. Check that the selected model supports image output.".into());
    }
    Ok(out)
}

/// Tests connectivity and API key validity against `GET {base_url}/models`.
#[cfg(not(target_arch = "wasm32"))]
pub fn test_connection(cfg: &GeminiConfig) -> Result<ConnectionStatus, String> {
    let clean = cfg.clone().sanitized();
    let api_key = clean.effective_api_key().ok_or_else(|| "No Gemini API key is configured. Please enter your API key first.".to_string())?;
    let url = format!("{}/models", clean.base_url);
    let agent = http_agent(15)?;
    let mut resp = agent.get(&url).header("x-goog-api-key", &api_key).call().map_err(|e| format!("Gemini connection failed: {e}"))?;
    let status = resp.status().as_u16();
    let text = resp.body_mut().read_to_string().map_err(|e| format!("Failed to read Gemini response: {e}"))?;
    if !(200..300).contains(&status) {
        return Err(parse_gemini_error(status, &text));
    }
    let parsed: Value = serde_json::from_str(&text).map_err(|e| format!("Unexpected JSON from Gemini: {e}"))?;
    let models = parsed.get("models").and_then(Value::as_array);
    let model_count = models.map_or(0, Vec::len);
    let target_name = format!("models/{}", clean.model);
    let model_available = models.is_some_and(|list| {
        list.iter().any(|m| {
            let name = m.get("name").and_then(Value::as_str).unwrap_or_default();
            name == target_name || name == clean.model
        })
    });
    let message = if model_available {
        format!("Connected to Google Gemini ({model_count} models available; {} is ready).", clean.model)
    } else {
        format!("Connected to Google Gemini ({model_count} models listed). Selected model: {}.", clean.model)
    };
    Ok(ConnectionStatus { ok: true, model_available, model_count, message })
}

#[cfg(target_arch = "wasm32")]
pub fn test_connection(_cfg: &GeminiConfig) -> Result<ConnectionStatus, String> {
    Err("Direct Gemini API requests are only available in the native desktop/CLI build of PhotoCraft.".into())
}

/// Calls Gemini `POST {base_url}/models/{model}:generateContent` to produce `req.variations`
/// edited variations.
#[cfg(not(target_arch = "wasm32"))]
pub fn edit_images(cfg: &GeminiConfig, req: &GeminiEditRequest) -> Result<Vec<DecodedImage>, String> {
    let clean = cfg.clone().sanitized();
    let api_key = clean
        .effective_api_key()
        .ok_or_else(|| "Gemini AI plug-in is not signed in. Open Filter › Plug-ins › Gemini AI Settings… to enter your Gemini API key.".to_string())?;
    let model = if req.model.trim().is_empty() { clean.model.as_str() } else { req.model.trim() };
    let url = format!("{}/models/{model}:generateContent", clean.base_url);
    let payload = serde_json::to_vec(&build_generate_content_body(req)).map_err(|e| format!("Failed to encode Gemini request: {e}"))?;
    let count = req.variations.clamp(chatgpt::MIN_VARIATIONS, chatgpt::MAX_VARIATIONS) as usize;
    let agent = http_agent(180)?;

    let mut results = Vec::with_capacity(count);
    for _ in 0..count {
        let mut resp = agent
            .post(&url)
            .header("x-goog-api-key", &api_key)
            .header("Content-Type", "application/json")
            .send(payload.as_slice())
            .map_err(|e| format!("Gemini image edit request failed: {e}"))?;
        let status = resp.status().as_u16();
        let text = resp.body_mut().read_to_string().map_err(|e| format!("Failed to read Gemini response: {e}"))?;
        if !(200..300).contains(&status) {
            return Err(parse_gemini_error(status, &text));
        }
        let parsed: Value = serde_json::from_str(&text).map_err(|e| format!("Invalid JSON from Gemini API: {e}"))?;
        let imgs = extract_response_images(&parsed)?;
        if let Some(first) = imgs.into_iter().next() {
            results.push(first);
        }
    }
    if results.is_empty() {
        return Err("Gemini returned zero generated variations.".into());
    }
    Ok(results)
}

#[cfg(target_arch = "wasm32")]
pub fn edit_images(_cfg: &GeminiConfig, _req: &GeminiEditRequest) -> Result<Vec<DecodedImage>, String> {
    Err("Gemini Generative Fill / Expand requires the native desktop or CLI build of PhotoCraft.".into())
}

#[cfg(not(target_arch = "wasm32"))]
fn http_agent(timeout_secs: u64) -> Result<ureq::Agent, String> {
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(timeout_secs)))
        .http_status_as_error(false)
        .build();
    Ok(ureq::Agent::new_with_config(config))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read as _, Write as _};
    use std::net::TcpListener;

    fn solid_png(w: u32, h: u32, rgba: [u8; 4]) -> Vec<u8> {
        let mut buf = Vec::with_capacity((w * h * 4) as usize);
        for _ in 0..(w * h) {
            buf.extend_from_slice(&rgba);
        }
        chatgpt::encode_rgba_png(w, h, &buf).unwrap()
    }

    fn spawn_mock_server(responses: Vec<(&'static str, String)>) -> (String, std::thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
            let mut seen = Vec::new();
            for (status, body) in responses {
                let (mut stream, _) = listener.accept().unwrap();
                stream.set_read_timeout(Some(std::time::Duration::from_secs(5))).unwrap();
                let mut req_buf = Vec::new();
                let mut tmp = [0u8; 4096];
                let mut content_length: Option<usize> = None;
                let mut header_end: Option<usize> = None;
                loop {
                    let n = stream.read(&mut tmp).unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    req_buf.extend_from_slice(&tmp[..n]);
                    if header_end.is_none()
                        && let Some(pos) = req_buf.windows(4).position(|w| w == b"\r\n\r\n")
                    {
                        header_end = Some(pos + 4);
                        let headers = String::from_utf8_lossy(&req_buf[..pos]);
                        for line in headers.lines() {
                            if let Some((k, v)) = line.split_once(':')
                                && k.trim().eq_ignore_ascii_case("content-length")
                            {
                                content_length = v.trim().parse::<usize>().ok();
                            }
                        }
                    }
                    if let Some(end) = header_end
                        && req_buf.len() >= end + content_length.unwrap_or(0)
                    {
                        break;
                    }
                }
                seen.push(String::from_utf8_lossy(&req_buf).into_owned());
                let resp = format!("HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
                let _ = stream.write_all(resp.as_bytes());
            }
            seen
        });
        (format!("http://{addr}/v1beta"), handle)
    }

    #[test]
    fn pick_aspect_ratio_matches_nearest_supported_ratio() {
        assert_eq!(pick_aspect_ratio(1000, 1000), "1:1");
        assert_eq!(pick_aspect_ratio(1920, 1080), "16:9");
        assert_eq!(pick_aspect_ratio(1080, 1920), "9:16");
        assert_eq!(pick_aspect_ratio(1200, 900), "4:3");
        assert_eq!(pick_aspect_ratio(2100, 900), "21:9");
    }

    #[test]
    fn test_connection_checks_gemini_models() {
        let body = json!({
            "models": [
                {"name": "models/gemini-3.1-flash-image"},
                {"name": "models/gemini-3-pro-image"}
            ]
        })
        .to_string();
        let (base_url, handle) = spawn_mock_server(vec![("200 OK", body)]);
        let cfg = GeminiConfig { api_key: "AIzaTestKey1234567890".into(), base_url, model: "gemini-3.1-flash-image".into(), ..GeminiConfig::default() };
        let status = test_connection(&cfg).unwrap();
        assert!(status.ok);
        assert!(status.model_available);
        assert_eq!(status.model_count, 2);
        let reqs = handle.join().unwrap();
        assert!(reqs[0].contains("GET /v1beta/models"));
        assert!(reqs[0].contains("AIzaTestKey1234567890"));
    }

    #[test]
    fn edit_images_calls_generate_content_and_decodes_variations() {
        let b64 = base64::engine::general_purpose::STANDARD;
        let v1 = json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"text": "Done"},
                        {"inlineData": {"mimeType": "image/png", "data": b64.encode(solid_png(8, 8, [0, 200, 80, 255]))}}
                    ]
                }
            }]
        })
        .to_string();
        let v2 = json!({
            "candidates": [{
                "content": {
                    "parts": [
                        {"inlineData": {"mimeType": "image/png", "data": b64.encode(solid_png(8, 8, [220, 40, 180, 255]))}}
                    ]
                }
            }]
        })
        .to_string();
        let (base_url, handle) = spawn_mock_server(vec![("200 OK", v1), ("200 OK", v2)]);
        let cfg = GeminiConfig { api_key: "AIzaTestEditKey1234".into(), base_url, model: "gemini-3.1-flash-image".into(), variations: 2, ..GeminiConfig::default() };
        let req = GeminiEditRequest {
            image_png: solid_png(8, 8, [100, 100, 100, 255]),
            mask_bw_png: solid_png(8, 8, [255, 255, 255, 255]),
            prompt: "tropical palm trees".into(),
            model: "gemini-3.1-flash-image".into(),
            image_size: "1K".into(),
            aspect_ratio: "1:1".into(),
            variations: 2,
            is_expand: false,
        };
        let out = edit_images(&cfg, &req).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!(&out[0].rgba[0..4], &[0, 200, 80, 255]);
        assert_eq!(&out[1].rgba[0..4], &[220, 40, 180, 255]);
        let reqs = handle.join().unwrap();
        assert_eq!(reqs.len(), 2);
        assert!(reqs[0].contains("POST /v1beta/models/gemini-3.1-flash-image:generateContent"));
        assert!(reqs[0].contains("tropical palm trees"));
        assert!(reqs[0].contains("responseModalities"));
    }

    #[test]
    fn error_and_safety_block_are_reported_clearly() {
        let body = json!({"error": {"message": "API key not valid."}}).to_string();
        let (base_url, _handle) = spawn_mock_server(vec![("400 Bad Request", body)]);
        let cfg = GeminiConfig { api_key: "AIzaInvalidKey".into(), base_url, ..GeminiConfig::default() };
        let err = test_connection(&cfg).unwrap_err();
        assert!(err.contains("400") && err.contains("API key not valid"), "{err}");

        let blocked = json!({"candidates": [{"finishReason": "IMAGE_SAFETY", "content": {"parts": []}}]});
        let err = extract_response_images(&blocked).unwrap_err();
        assert!(err.contains("IMAGE_SAFETY"), "{err}");
    }
}
