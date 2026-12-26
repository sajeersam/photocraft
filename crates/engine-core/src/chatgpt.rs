//! Built-in ChatGPT / OpenAI Images API plug-in client and credential store.
//!
//! Powers **Generative Fill** (`edit.generativeFill`) and **Generative Expand**
//! (`edit.generativeExpand`) through OpenAI's official Images API (`/v1/images/edits`).
//!
//! Credentials live in a dedicated per-user config file (`chatgpt_plugin.json`, `0o600` on Unix)
//! separate from `Preferences`, so API keys never leak into exported preferences, logs, or MCP
//! dumps.

use std::sync::{OnceLock, RwLock};

use base64::Engine as _;
use photocraft_color::PixelFormat;
use photocraft_geom::Rect;
use photocraft_raster::Surface;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// Default OpenAI API base URL.
pub const DEFAULT_BASE_URL: &str = "https://api.openai.com/v1";

/// Default OpenAI image editing model.
pub const DEFAULT_MODEL: &str = "gpt-image-1";

/// Supported OpenAI image editing models offered in the settings UI.
pub const MODELS: &[&str] = &["gpt-image-1", "gpt-image-1.5", "gpt-image-1-mini", "dall-e-2"];

/// Supported quality tiers for `gpt-image-*` models.
pub const QUALITIES: &[&str] = &["auto", "low", "medium", "high"];

/// Minimum and maximum variations requested in a single edit call.
pub const MIN_VARIATIONS: u8 = 1;
pub const MAX_VARIATIONS: u8 = 4;

/// Default prompt when the user runs Generative Fill with an empty prompt.
pub const DEFAULT_FILL_PROMPT: &str =
    "Seamlessly fill and continue the surrounding image content naturally into the transparent masked region, matching lighting, perspective, textures, and color palette.";

/// Default prompt when the user runs Generative Expand with an empty prompt.
pub const DEFAULT_EXPAND_PROMPT: &str =
    "Seamlessly extend and outpaint the image naturally into the transparent expanded borders, matching lighting, perspective, textures, and style.";

/// Persistent configuration for the built-in ChatGPT / OpenAI image plug-in.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ChatGptConfig {
    /// OpenAI API key (`sk-...`). Stored privately on disk; never returned verbatim by commands.
    #[serde(default)]
    pub api_key: String,
    /// OpenAI-compatible API base URL (default: `https://api.openai.com/v1`).
    #[serde(default = "default_base_url")]
    pub base_url: String,
    /// Image editing model (default: `gpt-image-1`).
    #[serde(default = "default_model")]
    pub model: String,
    /// Image quality (`auto`, `low`, `medium`, `high`).
    #[serde(default = "default_quality")]
    pub quality: String,
    /// Number of variations to request per generation (`1..=4`).
    #[serde(default = "default_variations")]
    pub variations: u8,
    /// Optional `OpenAI-Organization` header.
    #[serde(default)]
    pub organization: String,
}

fn default_base_url() -> String {
    DEFAULT_BASE_URL.to_string()
}

fn default_model() -> String {
    DEFAULT_MODEL.to_string()
}

fn default_quality() -> String {
    "auto".to_string()
}

fn default_variations() -> u8 {
    3
}

impl Default for ChatGptConfig {
    fn default() -> Self {
        Self {
            api_key: String::new(),
            base_url: default_base_url(),
            model: default_model(),
            quality: default_quality(),
            variations: default_variations(),
            organization: String::new(),
        }
    }
}

impl ChatGptConfig {
    /// Returns the trimmed API key from config, or falls back to `OPENAI_API_KEY` env var.
    pub fn effective_api_key(&self) -> Option<String> {
        let saved = self.api_key.trim();
        if !saved.is_empty() {
            return Some(saved.to_string());
        }
        std::env::var("OPENAI_API_KEY").ok().map(|v| v.trim().to_string()).filter(|v| !v.is_empty())
    }

    /// Whether a usable API key is configured (saved or in `OPENAI_API_KEY`).
    pub fn is_logged_in(&self) -> bool {
        self.effective_api_key().is_some()
    }

    /// Whether the key comes from the `OPENAI_API_KEY` environment variable rather than saved config.
    pub fn using_env_key(&self) -> bool {
        self.api_key.trim().is_empty() && self.effective_api_key().is_some()
    }

    /// Normalizes fields (trims whitespace, clamps variation count, restores empty defaults).
    pub fn sanitized(mut self) -> Self {
        self.api_key = self.api_key.trim().to_string();
        self.base_url = self.base_url.trim().trim_end_matches('/').to_string();
        if self.base_url.is_empty() {
            self.base_url = default_base_url();
        }
        self.model = self.model.trim().to_string();
        if self.model.is_empty() {
            self.model = default_model();
        }
        self.quality = self.quality.trim().to_lowercase();
        if !QUALITIES.contains(&self.quality.as_str()) {
            self.quality = default_quality();
        }
        self.variations = self.variations.clamp(MIN_VARIATIONS, MAX_VARIATIONS);
        self.organization = self.organization.trim().to_string();
        self
    }

    /// Safe JSON summary that masks the API key so secrets are never leaked.
    pub fn public_json(&self) -> Value {
        let effective = self.effective_api_key();
        json!({
            "loggedIn": effective.is_some(),
            "usingEnvKey": self.using_env_key(),
            "maskedKey": effective.as_deref().map(mask_api_key),
            "baseUrl": self.base_url,
            "model": self.model,
            "quality": self.quality,
            "variations": self.variations,
            "organization": self.organization,
        })
    }
}

/// Masks an API key for display (e.g. `sk-...1234`), never exposing the full secret.
pub fn mask_api_key(key: &str) -> String {
    let trimmed = key.trim();
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() <= 8 {
        return "••••".to_string();
    }
    let prefix: String = chars.iter().take(4).collect();
    let suffix: String = chars[chars.len() - 4..].iter().collect();
    format!("{prefix}••••{suffix}")
}

/// Result of testing connectivity to OpenAI's `/models` endpoint.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ConnectionStatus {
    pub ok: bool,
    pub model_available: bool,
    pub model_count: usize,
    pub message: String,
}

/// Decoded RGBA8 image returned by the OpenAI Images API.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

/// Parameters for an OpenAI `/v1/images/edits` call.
#[derive(Clone, Debug)]
pub struct EditRequest {
    pub image_png: Vec<u8>,
    pub mask_png: Vec<u8>,
    pub prompt: String,
    pub model: String,
    pub quality: String,
    pub variations: u8,
    pub size: String,
}

static STORE: OnceLock<RwLock<ChatGptConfig>> = OnceLock::new();

fn store() -> &'static RwLock<ChatGptConfig> {
    STORE.get_or_init(|| RwLock::new(load_from_disk().unwrap_or_default().sanitized()))
}

/// Returns the current ChatGPT plug-in configuration.
pub fn config() -> ChatGptConfig {
    store().read().map(|g| g.clone()).unwrap_or_default()
}

/// Updates the ChatGPT plug-in configuration in memory and (optionally) persists it on disk.
pub fn set_config(next: ChatGptConfig, persist: bool) -> Result<ChatGptConfig, String> {
    let clean = next.sanitized();
    if let Ok(mut guard) = store().write() {
        *guard = clean.clone();
    }
    if persist {
        save_to_disk(&clean)?;
    }
    Ok(clean)
}

/// Clears the saved API key (signs out) while preserving model/quality preferences.
pub fn logout(persist: bool) -> Result<ChatGptConfig, String> {
    let mut cfg = config();
    cfg.api_key.clear();
    set_config(cfg, persist)
}

/// Whether the user has a valid API key configured.
pub fn is_logged_in() -> bool {
    config().is_logged_in()
}

#[cfg(not(target_arch = "wasm32"))]
fn config_file_path() -> Option<std::path::PathBuf> {
    dirs::config_dir().map(|dir| dir.join("photocraft").join("chatgpt_plugin.json"))
}

#[cfg(not(target_arch = "wasm32"))]
fn load_from_disk() -> Option<ChatGptConfig> {
    let path = config_file_path()?;
    let text = std::fs::read_to_string(path).ok()?;
    serde_json::from_str(&text).ok()
}

#[cfg(target_arch = "wasm32")]
fn load_from_disk() -> Option<ChatGptConfig> {
    None
}

#[cfg(not(target_arch = "wasm32"))]
fn save_to_disk(cfg: &ChatGptConfig) -> Result<(), String> {
    let Some(path) = config_file_path() else {
        return Err("Could not locate OS config directory for ChatGPT plug-in settings.".into());
    };
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("Failed to create config directory: {e}"))?;
    }
    let body = serde_json::to_string_pretty(cfg).map_err(|e| format!("Failed to serialize ChatGPT config: {e}"))?;
    std::fs::write(&path, body).map_err(|e| format!("Failed to write ChatGPT config: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt as _;
        let _ = std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

#[cfg(target_arch = "wasm32")]
fn save_to_disk(_cfg: &ChatGptConfig) -> Result<(), String> {
    Ok(())
}

/// Picks the closest OpenAI Images API output size for `(width, height)` and `model`.
pub fn pick_api_size(width: u32, height: u32, model: &str) -> &'static str {
    let w = width.max(1) as f64;
    let h = height.max(1) as f64;
    if model.eq_ignore_ascii_case("dall-e-2") {
        let max_side = width.max(height);
        return if max_side <= 256 {
            "256x256"
        } else if max_side <= 512 {
            "512x512"
        } else {
            "1024x1024"
        };
    }
    let ratio = w / h;
    if ratio > 1.2 {
        "1536x1024"
    } else if ratio < 0.83 {
        "1024x1536"
    } else {
        "1024x1024"
    }
}

/// Encodes straight-alpha RGBA8 bytes as PNG using `photocraft_codecs`.
pub fn encode_rgba_png(width: u32, height: u32, rgba: &[u8]) -> Result<Vec<u8>, String> {
    let expected = (width as usize).saturating_mul(height as usize).saturating_mul(4);
    if rgba.len() != expected {
        return Err(format!("RGBA buffer size mismatch: got {}, expected {expected}", rgba.len()));
    }
    let img = photocraft_codecs::Image::from_u8(width, height, photocraft_codecs::ChannelLayout::Rgba, rgba.to_vec())
        .map_err(|e| format!("Failed to build RGBA image: {e}"))?;
    photocraft_codecs::encode(&img, photocraft_codecs::Format::Png, &Default::default()).map_err(|e| format!("Failed to encode PNG: {e}"))
}

/// Decodes PNG/JPEG/WebP image bytes returned by the API into RGBA8.
pub fn decode_api_image(bytes: &[u8]) -> Result<DecodedImage, String> {
    let img = photocraft_codecs::decode(bytes).map_err(|e| format!("Failed to decode generated image: {e}"))?;
    let (width, height) = img.dimensions();
    let rgba = img.to_rgba8();
    Ok(DecodedImage { width, height, rgba })
}

/// Bilinear resize of an RGBA8 [`DecodedImage`] to `(dst_w, dst_h)`.
pub fn resize_rgba_bilinear(src: &DecodedImage, dst_w: u32, dst_h: u32) -> Vec<u8> {
    let (dw, dh) = (dst_w.max(1) as usize, dst_h.max(1) as usize);
    let (sw, sh) = (src.width.max(1) as usize, src.height.max(1) as usize);
    if sw == dw && sh == dh && src.rgba.len() == dw * dh * 4 {
        return src.rgba.clone();
    }
    let mut out = vec![0u8; dw * dh * 4];
    for y in 0..dh {
        let fy = ((y as f64 + 0.5) * (sh as f64) / (dh as f64) - 0.5).clamp(0.0, (sh - 1) as f64);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = fy - y0 as f64;
        for x in 0..dw {
            let fx = ((x as f64 + 0.5) * (sw as f64) / (dw as f64) - 0.5).clamp(0.0, (sw - 1) as f64);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = fx - x0 as f64;
            let dst_idx = (y * dw + x) * 4;
            let i00 = (y0 * sw + x0) * 4;
            let i10 = (y0 * sw + x1) * 4;
            let i01 = (y1 * sw + x0) * 4;
            let i11 = (y1 * sw + x1) * 4;
            for c in 0..4 {
                let c00 = f64::from(*src.rgba.get(i00 + c).unwrap_or(&0));
                let c10 = f64::from(*src.rgba.get(i10 + c).unwrap_or(&0));
                let c01 = f64::from(*src.rgba.get(i01 + c).unwrap_or(&0));
                let c11 = f64::from(*src.rgba.get(i11 + c).unwrap_or(&0));
                let top = c00 + (c10 - c00) * wx;
                let bot = c01 + (c11 - c01) * wx;
                let val = top + (bot - top) * wy;
                out[dst_idx + c] = val.round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    out
}

/// Converts a decoded API variation into a PhotoCraft [`Surface`] aligned at `target_rect`,
/// masked by `mask_alpha` (`0.0` = untouched/transparent, `1.0` = fully generated).
pub fn build_variation_surface(decoded: &DecodedImage, target_rect: Rect, mask_alpha: &[f32], format: PixelFormat) -> Surface {
    let w = target_rect.width().max(1);
    let h = target_rect.height().max(1);
    let resized = resize_rgba_bilinear(decoded, w, h);
    let ch = format.channels();
    let count = (w as usize) * (h as usize);
    let mut data = vec![0.0_f32; count * ch];
    let mut px_buf = [0.0_f32; 8];
    for idx in 0..count {
        let m = mask_alpha.get(idx).copied().unwrap_or(1.0).clamp(0.0, 1.0);
        if m <= 0.0 {
            continue;
        }
        let base = idx * 4;
        let rgba = [
            f32::from(resized[base]) / 255.0,
            f32::from(resized[base + 1]) / 255.0,
            f32::from(resized[base + 2]) / 255.0,
            (f32::from(resized[base + 3]) / 255.0) * m,
        ];
        let written = photocraft_raster::from_rgba_into(&format, rgba, &mut px_buf[..ch]);
        let dst = idx * ch;
        data[dst..dst + written].copy_from_slice(&px_buf[..written]);
    }
    let mut surface = Surface::new(format);
    surface.write_region(target_rect, &data);
    surface
}

/// Builds an RFC 7578 `multipart/form-data` payload for `/v1/images/edits`.
pub fn build_multipart_body(req: &EditRequest, boundary: &str) -> Vec<u8> {
    let mut body = Vec::with_capacity(req.image_png.len() + req.mask_png.len() + 2048);
    let mut push_field = |name: &str, value: &str| {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes());
        body.extend_from_slice(value.as_bytes());
        body.extend_from_slice(b"\r\n");
    };
    push_field("model", &req.model);
    push_field("prompt", &req.prompt);
    push_field("n", &req.variations.clamp(MIN_VARIATIONS, MAX_VARIATIONS).to_string());
    if !req.size.is_empty() {
        push_field("size", &req.size);
    }
    if req.model.eq_ignore_ascii_case("dall-e-2") {
        push_field("response_format", "b64_json");
    } else if !req.quality.is_empty() && req.quality != "auto" {
        push_field("quality", &req.quality);
    }

    let mut push_file = |name: &str, filename: &str, bytes: &[u8]| {
        body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
        body.extend_from_slice(format!("Content-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\n").as_bytes());
        body.extend_from_slice(b"Content-Type: image/png\r\n\r\n");
        body.extend_from_slice(bytes);
        body.extend_from_slice(b"\r\n");
    };
    push_file("image", "image.png", &req.image_png);
    push_file("mask", "mask.png", &req.mask_png);
    body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
    body
}

/// Extracts a concise human-readable error message from an OpenAI JSON error body.
pub fn parse_openai_error(status: u16, body: &str) -> String {
    if let Ok(val) = serde_json::from_str::<Value>(body)
        && let Some(msg) = val.pointer("/error/message").and_then(Value::as_str)
        && !msg.trim().is_empty()
    {
        return format!("OpenAI API error (HTTP {status}): {}", msg.trim());
    }
    match status {
        401 => "OpenAI authentication failed (HTTP 401): please check your API key in ChatGPT AI Settings.".into(),
        403 => "OpenAI access denied (HTTP 403): your API key or organization may not have access to this image model.".into(),
        429 => "OpenAI rate limit or quota exceeded (HTTP 429): please check your OpenAI billing/usage limits.".into(),
        _ => {
            let snippet: String = body.trim().chars().take(240).collect();
            if snippet.is_empty() {
                format!("OpenAI API request failed with HTTP {status}.")
            } else {
                format!("OpenAI API error (HTTP {status}): {snippet}")
            }
        }
    }
}

/// Tests the configured OpenAI API key against `GET {base_url}/models`.
#[cfg(not(target_arch = "wasm32"))]
pub fn test_connection(cfg: &ChatGptConfig) -> Result<ConnectionStatus, String> {
    let clean = cfg.clone().sanitized();
    let api_key = clean.effective_api_key().ok_or_else(|| "No OpenAI API key is configured. Please enter your API key first.".to_string())?;
    let url = format!("{}/models", clean.base_url);
    let agent = http_agent(15)?;
    let mut req = agent.get(&url).header("Authorization", &format!("Bearer {api_key}"));
    if !clean.organization.is_empty() {
        req = req.header("OpenAI-Organization", &clean.organization);
    }
    let mut resp = req.call().map_err(|e| format!("Connection failed: {e}"))?;
    let status = resp.status().as_u16();
    let text = resp.body_mut().read_to_string().map_err(|e| format!("Failed to read response: {e}"))?;
    if !(200..300).contains(&status) {
        return Err(parse_openai_error(status, &text));
    }
    let parsed: Value = serde_json::from_str(&text).map_err(|e| format!("Unexpected response from OpenAI: {e}"))?;
    let models = parsed.get("data").and_then(Value::as_array);
    let model_count = models.map_or(0, Vec::len);
    let model_available = models.is_some_and(|list| list.iter().any(|m| m.get("id").and_then(Value::as_str) == Some(clean.model.as_str())));
    let message = if model_available {
        format!("Connected to OpenAI ({model_count} models available; {} is ready).", clean.model)
    } else {
        format!("Connected to OpenAI ({model_count} models listed). Selected model: {}.", clean.model)
    };
    Ok(ConnectionStatus { ok: true, model_available, model_count, message })
}

/// Web builds cannot perform direct desktop TLS requests; report clearly.
#[cfg(target_arch = "wasm32")]
pub fn test_connection(_cfg: &ChatGptConfig) -> Result<ConnectionStatus, String> {
    Err("Direct OpenAI API requests are only available in the native desktop/CLI build of PhotoCraft.".into())
}

/// Calls OpenAI's `POST {base_url}/images/edits` and decodes all returned image variations.
#[cfg(not(target_arch = "wasm32"))]
pub fn edit_images(cfg: &ChatGptConfig, req: &EditRequest) -> Result<Vec<DecodedImage>, String> {
    let clean = cfg.clone().sanitized();
    let api_key = clean
        .effective_api_key()
        .ok_or_else(|| "ChatGPT AI plug-in is not signed in. Open Filter › Plug-ins › ChatGPT AI Settings… to enter your OpenAI API key.".to_string())?;
    let boundary = format!("PhotoCraftBoundary{:016x}", boundary_nonce());
    let payload = build_multipart_body(req, &boundary);
    let url = format!("{}/images/edits", clean.base_url);
    let agent = http_agent(180)?;
    let mut http_req = agent
        .post(&url)
        .header("Authorization", &format!("Bearer {api_key}"))
        .header("Content-Type", &format!("multipart/form-data; boundary={boundary}"));
    if !clean.organization.is_empty() {
        http_req = http_req.header("OpenAI-Organization", &clean.organization);
    }
    let mut resp = http_req.send(payload.as_slice()).map_err(|e| format!("OpenAI image edit request failed: {e}"))?;
    let status = resp.status().as_u16();
    let text = resp.body_mut().read_to_string().map_err(|e| format!("Failed to read OpenAI response: {e}"))?;
    if !(200..300).contains(&status) {
        return Err(parse_openai_error(status, &text));
    }
    let parsed: Value = serde_json::from_str(&text).map_err(|e| format!("Invalid JSON from OpenAI Images API: {e}"))?;
    let items = parsed.get("data").and_then(Value::as_array).ok_or_else(|| "OpenAI response contained no `data` array.".to_string())?;
    if items.is_empty() {
        return Err("OpenAI returned zero generated variations.".into());
    }
    let mut decoded = Vec::with_capacity(items.len());
    for item in items {
        if let Some(b64) = item.get("b64_json").and_then(Value::as_str) {
            let bytes = base64::engine::general_purpose::STANDARD.decode(b64.trim()).map_err(|e| format!("Failed to decode base64 image: {e}"))?;
            decoded.push(decode_api_image(&bytes)?);
        } else if let Some(img_url) = item.get("url").and_then(Value::as_str) {
            let bytes = download_image_url(&agent, img_url)?;
            decoded.push(decode_api_image(&bytes)?);
        }
    }
    if decoded.is_empty() {
        return Err("OpenAI response did not include `b64_json` or `url` image payloads.".into());
    }
    Ok(decoded)
}

#[cfg(target_arch = "wasm32")]
pub fn edit_images(_cfg: &ChatGptConfig, _req: &EditRequest) -> Result<Vec<DecodedImage>, String> {
    Err("ChatGPT Generative Fill / Expand requires the native desktop or CLI build of PhotoCraft.".into())
}

#[cfg(not(target_arch = "wasm32"))]
fn http_agent(timeout_secs: u64) -> Result<ureq::Agent, String> {
    let config = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_secs(timeout_secs)))
        .http_status_as_error(false)
        .build();
    Ok(ureq::Agent::new_with_config(config))
}

#[cfg(not(target_arch = "wasm32"))]
fn download_image_url(agent: &ureq::Agent, url: &str) -> Result<Vec<u8>, String> {
    let mut resp = agent.get(url).call().map_err(|e| format!("Failed to download generated image: {e}"))?;
    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        return Err(format!("Failed to download generated image (HTTP {status})."));
    }
    resp.body_mut()
        .with_config()
        .limit(64 * 1024 * 1024)
        .read_to_vec()
        .map_err(|e| format!("Failed to read generated image bytes: {e}"))
}

#[cfg(not(target_arch = "wasm32"))]
fn boundary_nonce() -> u64 {
    let nanos = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos());
    let ptr = &nanos as *const u128 as u64;
    (nanos as u64) ^ ((nanos >> 64) as u64).rotate_left(17) ^ ptr.rotate_right(9)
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
        encode_rgba_png(w, h, &buf).unwrap()
    }

    fn spawn_mock_server(status: &'static str, body: String) -> (String, std::thread::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = std::thread::spawn(move || {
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
                if let Some(end) = header_end {
                    let expected = content_length.unwrap_or(0);
                    if req_buf.len() >= end + expected {
                        break;
                    }
                }
            }
            let response = format!("HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            let _ = stream.write_all(response.as_bytes());
            String::from_utf8_lossy(&req_buf).into_owned()
        });
        (format!("http://{addr}/v1"), handle)
    }

    #[test]
    fn mask_api_key_hides_middle() {
        assert_eq!(mask_api_key("sk-proj-1234567890abcdef"), "sk-p••••cdef");
        assert_eq!(mask_api_key("short"), "••••");
    }

    #[test]
    fn pick_api_size_matches_aspect_ratio_and_model() {
        assert_eq!(pick_api_size(1000, 1000, "gpt-image-1"), "1024x1024");
        assert_eq!(pick_api_size(1920, 1080, "gpt-image-1"), "1536x1024");
        assert_eq!(pick_api_size(800, 1400, "gpt-image-1"), "1024x1536");
        assert_eq!(pick_api_size(200, 200, "dall-e-2"), "256x256");
        assert_eq!(pick_api_size(400, 400, "dall-e-2"), "512x512");
        assert_eq!(pick_api_size(900, 900, "dall-e-2"), "1024x1024");
    }

    #[test]
    fn test_connection_succeeds_and_checks_model() {
        let body = json!({
            "data": [
                {"id": "gpt-image-1"},
                {"id": "dall-e-2"}
            ]
        })
        .to_string();
        let (base_url, handle) = spawn_mock_server("200 OK", body);
        let cfg = ChatGptConfig { api_key: "sk-test-secret-1234".into(), base_url, model: "gpt-image-1".into(), ..ChatGptConfig::default() };
        let status = test_connection(&cfg).unwrap();
        assert!(status.ok);
        assert!(status.model_available);
        assert_eq!(status.model_count, 2);
        let raw_req = handle.join().unwrap();
        assert!(raw_req.contains("GET /v1/models"));
        assert!(raw_req.contains("sk-test-secret-1234"));
    }

    #[test]
    fn edit_images_sends_multipart_and_decodes_variations() {
        let v1_png = solid_png(8, 8, [255, 0, 0, 255]);
        let v2_png = solid_png(8, 8, [0, 0, 255, 255]);
        let b64 = base64::engine::general_purpose::STANDARD;
        let body = json!({
            "data": [
                {"b64_json": b64.encode(&v1_png)},
                {"b64_json": b64.encode(&v2_png)}
            ]
        })
        .to_string();
        let (base_url, handle) = spawn_mock_server("200 OK", body);
        let cfg = ChatGptConfig { api_key: "sk-test-secret-9999".into(), base_url, model: "gpt-image-1".into(), variations: 2, ..ChatGptConfig::default() };
        let req = EditRequest {
            image_png: solid_png(8, 8, [128, 128, 128, 255]),
            mask_png: solid_png(8, 8, [0, 0, 0, 0]),
            prompt: "a golden sunset".into(),
            model: "gpt-image-1".into(),
            quality: "high".into(),
            variations: 2,
            size: "1024x1024".into(),
        };
        let out = edit_images(&cfg, &req).unwrap();
        assert_eq!(out.len(), 2);
        assert_eq!((out[0].width, out[0].height), (8, 8));
        assert_eq!(&out[0].rgba[0..4], &[255, 0, 0, 255]);
        assert_eq!(&out[1].rgba[0..4], &[0, 0, 255, 255]);
        let raw_req = handle.join().unwrap();
        assert!(raw_req.contains("POST /v1/images/edits"));
        assert!(raw_req.contains("a golden sunset"));
        assert!(raw_req.contains("name=\"image\"; filename=\"image.png\""));
        assert!(raw_req.contains("name=\"mask\"; filename=\"mask.png\""));
    }

    #[test]
    fn unauthorized_error_reports_clear_message() {
        let body = json!({"error": {"message": "Incorrect API key provided"}}).to_string();
        let (base_url, _handle) = spawn_mock_server("401 Unauthorized", body);
        let cfg = ChatGptConfig { api_key: "sk-bad-key-1234".into(), base_url, ..ChatGptConfig::default() };
        let err = test_connection(&cfg).unwrap_err();
        assert!(err.contains("401") && err.contains("Incorrect API key"), "{err}");
    }
}
