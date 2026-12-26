//! Built-in zero-API-cost AI plug-in UI:
//!
//! - **Web Bridge (ChatGPT Go / Gemini Pro)** (`plugin.webbridge.settings` + active session panel):
//!   exports a magenta-highlighted guide image + prompt, copies/opens `chatgpt.com` or
//!   `gemini.google.com`, and imports 1–4 generated images back via clipboard or file picker into
//!   a masked, non-destructive Generative Layer.
//! - **Local AI Settings (ComfyUI / Automatic1111)** (`plugin.localai.settings`):
//!   configures a local or Google Colab Stable Diffusion / FLUX server with live connection test.

use serde_json::{Value, json};

use photocraft_engine::chatgpt::{self, ConnectionStatus, DecodedImage};
use photocraft_engine::generative_cmds::{self, PreparedBackend, PreparedGenerativeJob};
use photocraft_engine::local_ai::{self, LocalAiBackend, LocalAiConfig};
use photocraft_engine::web_bridge::{self, WebBridgeConfig, WebBridgeExport, WebBridgeTarget};

use crate::PhotocraftApp;

/// An active interactive Web Bridge session awaiting 1–4 results pasted or imported from the browser.
pub(crate) struct ActiveWebBridge {
    pub(crate) job: PreparedGenerativeJob,
    pub(crate) target: WebBridgeTarget,
    pub(crate) web_url: String,
    pub(crate) web_prompt: String,
    pub(crate) guide_width: u32,
    pub(crate) guide_height: u32,
    pub(crate) guide_rgba: Vec<u8>,
    pub(crate) export: Option<WebBridgeExport>,
    pub(crate) variations: Vec<photocraft_raster::Surface>,
    pub(crate) status: Option<(bool, String)>,
}

/// UI state for Local AI and Web Bridge dialogs, owned inside [`crate::chatgpt_ui::State`].
pub(crate) struct FreeAiState {
    pub(crate) local_settings_open: bool,
    local_backend: LocalAiBackend,
    local_base_url: String,
    local_model: String,
    local_negative: String,
    local_steps: u32,
    local_cfg_scale: f32,
    local_denoise: f32,
    local_variations: u8,
    local_status: Option<(bool, String)>,
    #[cfg(not(target_arch = "wasm32"))]
    local_test_rx: Option<std::sync::mpsc::Receiver<Result<ConnectionStatus, String>>>,

    pub(crate) web_settings_open: bool,
    web_target: WebBridgeTarget,
    web_custom_url: String,
    web_auto_open: bool,
    web_auto_copy: bool,
    web_settings_status: Option<(bool, String)>,

    pub(crate) active_web: Option<ActiveWebBridge>,
}

impl Default for FreeAiState {
    fn default() -> Self {
        let lcfg = local_ai::config();
        let wcfg = web_bridge::config();
        Self {
            local_settings_open: false,
            local_backend: lcfg.backend,
            local_base_url: lcfg.base_url,
            local_model: lcfg.model,
            local_negative: lcfg.negative_prompt,
            local_steps: lcfg.steps,
            local_cfg_scale: lcfg.cfg_scale,
            local_denoise: lcfg.denoising_strength,
            local_variations: lcfg.variations,
            local_status: None,
            #[cfg(not(target_arch = "wasm32"))]
            local_test_rx: None,

            web_settings_open: false,
            web_target: wcfg.target,
            web_custom_url: wcfg.custom_url,
            web_auto_open: wcfg.auto_open_browser,
            web_auto_copy: wcfg.auto_copy_image,
            web_settings_status: None,

            active_web: None,
        }
    }
}

/// Whether a Local AI or Web Bridge dialog is currently open.
pub(crate) fn dialog_open(state: &FreeAiState) -> bool {
    state.local_settings_open || state.web_settings_open || state.active_web.is_some()
}

/// Opens the Local AI Settings dialog populated with current config.
pub(crate) fn open_local_ai_settings(app: &mut PhotocraftApp) -> Value {
    let cfg = local_ai::config();
    let st = &mut app.chatgpt.free_ai;
    st.local_backend = cfg.backend;
    st.local_base_url = cfg.base_url;
    st.local_model = cfg.model;
    st.local_negative = cfg.negative_prompt;
    st.local_steps = cfg.steps;
    st.local_cfg_scale = cfg.cfg_scale;
    st.local_denoise = cfg.denoising_strength;
    st.local_variations = cfg.variations;
    st.local_status = None;
    st.local_settings_open = true;
    json!({"dialog": "localai.settings"})
}

/// Opens the Web Bridge Settings dialog populated with current config.
pub(crate) fn open_web_bridge_settings(app: &mut PhotocraftApp) -> Value {
    let cfg = web_bridge::config();
    let st = &mut app.chatgpt.free_ai;
    st.web_target = cfg.target;
    st.web_custom_url = cfg.custom_url;
    st.web_auto_open = cfg.auto_open_browser;
    st.web_auto_copy = cfg.auto_copy_image;
    st.web_settings_status = None;
    st.web_settings_open = true;
    json!({"dialog": "webbridge.settings"})
}

/// Polls background Local AI connection tests once per frame.
pub(crate) fn tick(app: &mut PhotocraftApp, ctx: &egui::Context) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let st = &mut app.chatgpt.free_ai;
        let Some(rx) = st.local_test_rx.as_ref() else { return };
        match rx.try_recv() {
            Ok(Ok(status)) => {
                st.local_status = Some((true, status.message));
                st.local_test_rx = None;
                ctx.request_repaint();
            }
            Ok(Err(err)) => {
                st.local_status = Some((false, err));
                st.local_test_rx = None;
                ctx.request_repaint();
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                ctx.request_repaint();
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                st.local_status = Some((false, "Local AI connection test ended unexpectedly.".into()));
                st.local_test_rx = None;
            }
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (app, ctx);
    }
}

/// Starts an interactive Web Bridge session for a prepared Web Bridge generative job.
pub(crate) fn start_web_bridge_session(app: &mut PhotocraftApp, ctx: &egui::Context, job: PreparedGenerativeJob) {
    let PreparedBackend::WebBridge { target, guide_width, guide_height, guide_rgba, guide_png, original_png, mask_bw_png, web_prompt } =
        job.backend.clone()
    else {
        return;
    };
    let cfg = web_bridge::config();
    let web_url = target.url(&cfg.custom_url).to_string();

    let (export, mut notes) = match web_bridge::export_session_files(&guide_png, &original_png, &mask_bw_png, &web_prompt) {
        Ok(exp) => (Some(exp), Vec::new()),
        Err(err) => (None, vec![err]),
    };

    if cfg.auto_copy_image
        && let Some(set_img) = app.services.clipboard_set_image.as_mut()
        && set_img(guide_width, guide_height, &guide_rgba).is_ok()
    {
        notes.push("Guide image copied to clipboard — press Ctrl+V in your browser!".into());
    }

    if cfg.auto_open_browser {
        crate::links::open(app, ctx, &web_url);
    }

    let status = if notes.is_empty() {
        Some((true, format!("Web Bridge ready for {}. Upload or paste the guide image, then paste the generated result back here.", target.label())))
    } else {
        Some((true, notes.join(" ")))
    };

    app.chatgpt.free_ai.active_web = Some(ActiveWebBridge {
        job,
        target,
        web_url,
        web_prompt,
        guide_width,
        guide_height,
        guide_rgba,
        export,
        variations: Vec::new(),
        status,
    });
    app.ui.status = format!("Web Bridge session started ({}).", target.label());
    app.ui.status_error = false;
    ctx.request_repaint();
}

/// Renders Local AI Settings, Web Bridge Settings, and the active Web Bridge workflow panel.
pub(crate) fn show(app: &mut PhotocraftApp, ctx: &egui::Context) {
    show_local_ai_settings_dialog(app, ctx);
    show_web_bridge_settings_dialog(app, ctx);
    show_active_web_bridge_dialog(app, ctx);
}

fn draft_local_config(st: &FreeAiState) -> LocalAiConfig {
    LocalAiConfig {
        backend: st.local_backend,
        base_url: st.local_base_url.clone(),
        model: st.local_model.clone(),
        negative_prompt: st.local_negative.clone(),
        steps: st.local_steps,
        cfg_scale: st.local_cfg_scale,
        denoising_strength: st.local_denoise,
        variations: st.local_variations,
    }
    .sanitized()
}

fn is_testing_local(st: &FreeAiState) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        st.local_test_rx.is_some()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = st;
        false
    }
}

fn start_local_connection_test(app: &mut PhotocraftApp, cfg: LocalAiConfig) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let (tx, rx) = std::sync::mpsc::channel();
        app.chatgpt.free_ai.local_status = Some((true, format!("Testing connection to {}…", cfg.base_url)));
        app.chatgpt.free_ai.local_test_rx = Some(rx);
        std::thread::spawn(move || {
            let _ = tx.send(local_ai::test_connection(&cfg));
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        app.chatgpt.free_ai.local_status = Some((false, local_ai::test_connection(&cfg).err().unwrap_or_default()));
    }
}

enum LocalAction {
    None,
    Save,
    Test,
    Cancel,
}

fn show_local_ai_settings_dialog(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if !app.chatgpt.free_ai.local_settings_open {
        return;
    }
    let mut keep_open = true;
    let mut action = LocalAction::None;

    egui::Window::new(tl!("Local AI Settings (ComfyUI / Automatic1111)"))
        .id(egui::Id::unique("photocraft-localai-settings"))
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
        .default_width(470.0)
        .open(&mut keep_open)
        .show(ctx, |ui| {
            action = render_local_settings_body(ui, &mut app.chatgpt.free_ai);
        });

    if !keep_open || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        app.chatgpt.free_ai.local_settings_open = false;
        return;
    }

    match action {
        LocalAction::None => {}
        LocalAction::Cancel => {
            app.chatgpt.free_ai.local_settings_open = false;
        }
        LocalAction::Test => {
            let cfg = draft_local_config(&app.chatgpt.free_ai);
            start_local_connection_test(app, cfg);
        }
        LocalAction::Save => {
            let cfg = draft_local_config(&app.chatgpt.free_ai);
            match local_ai::set_config(cfg, true) {
                Ok(saved) => {
                    app.ui.status = format!("Local AI plug-in saved ({} at {}).", saved.backend.label(), saved.base_url);
                    app.ui.status_error = false;
                    app.chatgpt.free_ai.local_settings_open = false;
                }
                Err(err) => {
                    app.chatgpt.free_ai.local_status = Some((false, err));
                }
            }
        }
    }
}

fn render_local_settings_body(ui: &mut egui::Ui, st: &mut FreeAiState) -> LocalAction {
    let mut action = LocalAction::None;
    let testing = is_testing_local(st);

    ui.colored_label(
        egui::Color32::from_rgb(76, 175, 80),
        tl!("100% Free & Unlimited — runs on your PC GPU or a free Google Colab tunnel (no API key needed)."),
    );
    ui.add_space(6.0);

    let prev_backend = st.local_backend;
    egui::Grid::new("localai-settings-grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
        ui.label(tl!("Server:"));
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut st.local_backend, LocalAiBackend::A1111, tl!("Automatic1111 / Forge"));
            ui.selectable_value(&mut st.local_backend, LocalAiBackend::ComfyUi, tl!("ComfyUI"));
        });
        ui.end_row();

        if st.local_backend != prev_backend {
            let trimmed = st.local_base_url.trim();
            if trimmed.is_empty() || trimmed == prev_backend.default_url() {
                st.local_base_url = st.local_backend.default_url().to_string();
            }
        }

        ui.label(tl!("Server URL:"));
        ui.add(egui::TextEdit::singleline(&mut st.local_base_url).desired_width(320.0).hint_text(st.local_backend.default_url()));
        ui.end_row();

        ui.label(tl!("Checkpoint:"));
        ui.add(
            egui::TextEdit::singleline(&mut st.local_model)
                .desired_width(320.0)
                .hint_text(tl!("Optional (blank = active/first checkpoint on server)")),
        );
        ui.end_row();

        ui.label(tl!("Negative prompt:"));
        ui.add(egui::TextEdit::singleline(&mut st.local_negative).desired_width(320.0));
        ui.end_row();

        ui.label(tl!("Variations:"));
        ui.horizontal(|ui| {
            for n in chatgpt::MIN_VARIATIONS..=chatgpt::MAX_VARIATIONS {
                ui.selectable_value(&mut st.local_variations, n, n.to_string());
            }
        });
        ui.end_row();

        ui.label(tl!("Steps / CFG / Denoise:"));
        ui.horizontal(|ui| {
            ui.add(egui::DragValue::new(&mut st.local_steps).range(1..=150).prefix("Steps: "));
            ui.add(egui::DragValue::new(&mut st.local_cfg_scale).range(1.0..=30.0).speed(0.1).prefix("CFG: "));
            ui.add(egui::DragValue::new(&mut st.local_denoise).range(0.05..=1.0).speed(0.01).prefix("Denoise: "));
        });
        ui.end_row();
    });

    ui.add_space(4.0);
    let tip = match st.local_backend {
        LocalAiBackend::A1111 => tl!("Tip: Start Automatic1111 / Forge with `--api` (or paste your Google Colab tunnel URL above)."),
        LocalAiBackend::ComfyUi => tl!("Tip: Start ComfyUI on port 8188 (or paste your Google Colab tunnel URL above)."),
    };
    ui.small(tip);

    if let Some((ok, msg)) = &st.local_status {
        ui.add_space(6.0);
        let color = if *ok { egui::Color32::from_rgb(76, 175, 80) } else { egui::Color32::from_rgb(229, 83, 75) };
        ui.colored_label(color, msg);
    }

    ui.add_space(10.0);
    ui.separator();
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        if ui.add_enabled(!testing, egui::Button::new(tl!("Test Connection"))).clicked() {
            action = LocalAction::Test;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button(tl!("Save")).clicked() {
                action = LocalAction::Save;
            }
            if ui.button(tl!("Cancel")).clicked() {
                action = LocalAction::Cancel;
            }
        });
    });
    action
}

enum WebSettingsAction {
    None,
    Save,
    OpenBrowser,
    Cancel,
}

fn show_web_bridge_settings_dialog(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if !app.chatgpt.free_ai.web_settings_open {
        return;
    }
    let mut keep_open = true;
    let mut action = WebSettingsAction::None;

    egui::Window::new(tl!("Web Bridge Settings (ChatGPT Go / Gemini Pro)"))
        .id(egui::Id::unique("photocraft-webbridge-settings"))
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
        .default_width(460.0)
        .open(&mut keep_open)
        .show(ctx, |ui| {
            action = render_web_settings_body(ui, &mut app.chatgpt.free_ai);
        });

    if !keep_open || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        app.chatgpt.free_ai.web_settings_open = false;
        return;
    }

    match action {
        WebSettingsAction::None => {}
        WebSettingsAction::Cancel => {
            app.chatgpt.free_ai.web_settings_open = false;
        }
        WebSettingsAction::OpenBrowser => {
            let url = app.chatgpt.free_ai.web_target.url(&app.chatgpt.free_ai.web_custom_url).to_string();
            crate::links::open(app, ctx, &url);
        }
        WebSettingsAction::Save => {
            let cfg = WebBridgeConfig {
                target: app.chatgpt.free_ai.web_target,
                custom_url: app.chatgpt.free_ai.web_custom_url.clone(),
                auto_open_browser: app.chatgpt.free_ai.web_auto_open,
                auto_copy_image: app.chatgpt.free_ai.web_auto_copy,
            };
            match web_bridge::set_config(cfg, true) {
                Ok(saved) => {
                    app.ui.status = format!("Web Bridge saved (default: {}).", saved.target.label());
                    app.ui.status_error = false;
                    app.chatgpt.free_ai.web_settings_open = false;
                }
                Err(err) => {
                    app.chatgpt.free_ai.web_settings_status = Some((false, err));
                }
            }
        }
    }
}

fn render_web_settings_body(ui: &mut egui::Ui, st: &mut FreeAiState) -> WebSettingsAction {
    let mut action = WebSettingsAction::None;

    ui.colored_label(
        egui::Color32::from_rgb(76, 175, 80),
        tl!("Zero API fees — use your existing ChatGPT Go or Gemini Pro browser subscription."),
    );
    ui.add_space(6.0);
    ui.small(tl!(
        "How it works: Make a Selection (AI Fill) or expand the Crop box (Generative Expand), pick Web Bridge, paste the guide image into ChatGPT/Gemini, then click Paste Result in PhotoCraft."
    ));
    ui.add_space(8.0);

    egui::Grid::new("webbridge-settings-grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
        ui.label(tl!("Default Web AI:"));
        ui.horizontal_wrapped(|ui| {
            ui.selectable_value(&mut st.web_target, WebBridgeTarget::ChatGpt, tl!("ChatGPT Go / Web"));
            ui.selectable_value(&mut st.web_target, WebBridgeTarget::Gemini, tl!("Gemini Pro / Web"));
            ui.selectable_value(&mut st.web_target, WebBridgeTarget::Custom, tl!("Custom URL"));
        });
        ui.end_row();

        if st.web_target == WebBridgeTarget::Custom {
            ui.label(tl!("Custom URL:"));
            ui.add(egui::TextEdit::singleline(&mut st.web_custom_url).desired_width(300.0).hint_text("https://..."));
            ui.end_row();
        }
    });

    ui.add_space(4.0);
    ui.checkbox(&mut st.web_auto_open, tl!("Automatically open browser when starting Web Bridge"));
    ui.checkbox(&mut st.web_auto_copy, tl!("Automatically copy guide image to clipboard (ready for Ctrl+V)"));

    if let Some((ok, msg)) = &st.web_settings_status {
        ui.add_space(6.0);
        let color = if *ok { egui::Color32::from_rgb(76, 175, 80) } else { egui::Color32::from_rgb(229, 83, 75) };
        ui.colored_label(color, msg);
    }

    ui.add_space(10.0);
    ui.separator();
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        if ui.button(tl!("Open Web AI Now")).clicked() {
            action = WebSettingsAction::OpenBrowser;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button(tl!("Save")).clicked() {
                action = WebSettingsAction::Save;
            }
            if ui.button(tl!("Cancel")).clicked() {
                action = WebSettingsAction::Cancel;
            }
        });
    });
    action
}

enum BridgeAction {
    None,
    CopyImage,
    CopyPrompt,
    OpenFolder,
    OpenUrl(String),
    PasteClipboard,
    ImportFile,
    ClearVariations,
    Apply,
    Discard,
}

fn show_active_web_bridge_dialog(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if app.chatgpt.free_ai.active_web.is_none() {
        return;
    }
    let mut keep_open = true;
    let mut action = BridgeAction::None;

    egui::Window::new(tl!("Web Bridge — ChatGPT Go / Gemini Pro"))
        .id(egui::Id::unique("photocraft-webbridge-active"))
        .collapsible(true)
        .resizable(false)
        .default_width(480.0)
        .anchor(egui::Align2::RIGHT_TOP, egui::vec2(-20.0, 64.0))
        .open(&mut keep_open)
        .show(ctx, |ui| {
            if let Some(active) = app.chatgpt.free_ai.active_web.as_mut() {
                action = render_active_web_bridge_body(ui, active);
            }
        });

    if !keep_open {
        app.chatgpt.free_ai.active_web = None;
        return;
    }
    handle_bridge_action(app, ctx, action);
}

fn render_active_web_bridge_body(ui: &mut egui::Ui, active: &mut ActiveWebBridge) -> BridgeAction {
    let mut action = BridgeAction::None;
    let mode_label = match active.job.kind {
        generative_cmds::GenerativeJobKind::Fill => "Generative Fill",
        generative_cmds::GenerativeJobKind::Expand { .. } => "Generative Expand",
    };

    ui.label(format!("{mode_label}  •  {}  ({} × {} px)", active.target.label(), active.guide_width, active.guide_height));
    ui.add_space(6.0);

    ui.strong(tl!("Step 1 — Send image to browser (magenta = edit/expand area):"));
    ui.horizontal_wrapped(|ui| {
        if ui.button(tl!("Copy Guide Image (Ctrl+V)")).clicked() {
            action = BridgeAction::CopyImage;
        }
        if active.export.is_some() && ui.button(tl!("Open Export Folder")).clicked() {
            action = BridgeAction::OpenFolder;
        }
        if ui.button(tl!("Open ChatGPT Go")).clicked() {
            action = BridgeAction::OpenUrl(web_bridge::CHATGPT_WEB_URL.to_string());
        }
        if ui.button(tl!("Open Gemini Pro")).clicked() {
            action = BridgeAction::OpenUrl(web_bridge::GEMINI_WEB_URL.to_string());
        }
        if active.target == WebBridgeTarget::Custom && ui.button(tl!("Open Custom Web AI")).clicked() {
            action = BridgeAction::OpenUrl(active.web_url.clone());
        }
    });
    ui.add_space(6.0);

    ui.strong(tl!("Step 2 — Copy & paste this prompt with the image:"));
    ui.add(egui::TextEdit::multiline(&mut active.web_prompt).desired_rows(3).desired_width(450.0));
    if ui.button(tl!("Copy Prompt")).clicked() {
        action = BridgeAction::CopyPrompt;
    }
    ui.add_space(6.0);

    ui.strong(tl!("Step 3 — Bring generated image back into PhotoCraft:"));
    let count = active.variations.len();
    let can_add = count < usize::from(chatgpt::MAX_VARIATIONS);
    ui.horizontal_wrapped(|ui| {
        if ui.add_enabled(can_add, egui::Button::new(tl!("Paste Result from Clipboard"))).clicked() {
            action = BridgeAction::PasteClipboard;
        }
        if ui.add_enabled(can_add, egui::Button::new(tl!("Import Downloaded Image…"))).clicked() {
            action = BridgeAction::ImportFile;
        }
        if count > 0 && ui.button(tl!("Clear")).clicked() {
            action = BridgeAction::ClearVariations;
        }
    });
    ui.small(format!("Collected variations: {count} / {} (aligned & feathered automatically)", chatgpt::MAX_VARIATIONS));

    if let Some((ok, msg)) = &active.status {
        ui.add_space(6.0);
        let color = if *ok { egui::Color32::from_rgb(76, 175, 80) } else { egui::Color32::from_rgb(229, 83, 75) };
        ui.colored_label(color, msg);
    }

    ui.add_space(8.0);
    ui.separator();
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        if ui.button(tl!("Discard")).clicked() {
            action = BridgeAction::Discard;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let apply_label = if count > 0 { format!("Apply Generative Layer ({count})") } else { "Apply Generative Layer".into() };
            if ui.add_enabled(count > 0, egui::Button::new(apply_label)).clicked() {
                action = BridgeAction::Apply;
            }
        });
    });
    action
}

fn handle_bridge_action(app: &mut PhotocraftApp, ctx: &egui::Context, action: BridgeAction) {
    match action {
        BridgeAction::None => {}
        BridgeAction::Discard => {
            app.chatgpt.free_ai.active_web = None;
        }
        BridgeAction::ClearVariations => {
            if let Some(active) = app.chatgpt.free_ai.active_web.as_mut() {
                active.variations.clear();
                active.status = Some((true, "Cleared collected variations.".into()));
            }
        }
        BridgeAction::CopyImage => copy_guide_image_to_clipboard(app),
        BridgeAction::CopyPrompt => {
            if let Some(active) = app.chatgpt.free_ai.active_web.as_mut() {
                ctx.copy_text(active.web_prompt.clone());
                active.status = Some((true, "Prompt copied to clipboard — press Ctrl+V in ChatGPT / Gemini.".into()));
            }
        }
        BridgeAction::OpenFolder => {
            let folder = app.chatgpt.free_ai.active_web.as_ref().and_then(|a| a.export.as_ref()).map(|e| e.folder.to_string_lossy().into_owned());
            if let Some(path) = folder {
                crate::links::open_file(app, &path);
            }
        }
        BridgeAction::OpenUrl(url) => {
            crate::links::open(app, ctx, &url);
        }
        BridgeAction::PasteClipboard => paste_clipboard_into_web_bridge(app),
        BridgeAction::ImportFile => import_file_into_web_bridge(app),
        BridgeAction::Apply => apply_web_bridge_session(app),
    }
}

fn copy_guide_image_to_clipboard(app: &mut PhotocraftApp) {
    let Some(active) = app.chatgpt.free_ai.active_web.as_ref() else { return };
    let (w, h, rgba) = (active.guide_width, active.guide_height, active.guide_rgba.clone());
    let outcome = match app.services.clipboard_set_image.as_mut() {
        Some(set_img) => set_img(w, h, &rgba),
        None => Err("OS image clipboard is unavailable in this build. Use 'Open Export Folder' instead.".into()),
    };
    if let Some(active) = app.chatgpt.free_ai.active_web.as_mut() {
        active.status = match outcome {
            Ok(()) => Some((true, "Guide image copied! Switch to ChatGPT Go / Gemini Pro and press Ctrl+V.".into())),
            Err(err) => Some((false, err)),
        };
    }
}

fn paste_clipboard_into_web_bridge(app: &mut PhotocraftApp) {
    let read = match app.services.clipboard_get_image.as_mut() {
        Some(get_img) => get_img(),
        None => Err("OS image clipboard reader is unavailable. Use 'Import Downloaded Image…' instead.".into()),
    };
    let Some(active) = app.chatgpt.free_ai.active_web.as_mut() else { return };
    match read {
        Ok(Some((width, height, rgba))) => {
            let decoded = DecodedImage { width, height, rgba };
            let surf = generative_cmds::build_surface_from_decoded(&active.job, &decoded);
            active.variations.push(surf);
            let n = active.variations.len();
            active.status = Some((true, format!("Added variation #{n} from clipboard ({width}×{height}). Click Apply or add more.")));
        }
        Ok(None) => {
            active.status = Some((false, "No image found on the clipboard. Right-click the generated image in your browser and choose 'Copy image'.".into()));
        }
        Err(err) => {
            active.status = Some((false, format!("Could not read clipboard image: {err}")));
        }
    }
}

fn import_file_into_web_bridge(app: &mut PhotocraftApp) {
    let res = app.pick_file_bytes_filtered(&["png", "jpg", "jpeg", "webp"], |app, name, bytes| {
        let decoded = chatgpt::decode_api_image(&bytes)?;
        let Some(active) = app.chatgpt.free_ai.active_web.as_mut() else {
            return Err("Web Bridge session is no longer active.".into());
        };
        let surf = generative_cmds::build_surface_from_decoded(&active.job, &decoded);
        active.variations.push(surf);
        let n = active.variations.len();
        active.status = Some((true, format!("Added variation #{n} from {name} ({}×{}). Click Apply or add more.", decoded.width, decoded.height)));
        Ok(json!({"variation": n}))
    });
    if let Err(err) = res
        && let Some(active) = app.chatgpt.free_ai.active_web.as_mut()
    {
        active.status = Some((false, err));
    }
}

fn apply_web_bridge_session(app: &mut PhotocraftApp) {
    let Some(active) = app.chatgpt.free_ai.active_web.take() else { return };
    let is_expand = matches!(active.job.kind, generative_cmds::GenerativeJobKind::Expand { .. });
    let applied = app.with_document(active.job.doc_id, |app| {
        generative_cmds::apply_generative_result(&mut app.session, &active.job, active.variations).map_err(|e| e.to_string())
    });
    match applied {
        Ok(val) => {
            if is_expand {
                app.canvas_tools.crop.tool.discard();
                if let Some(view) = app.session.active_index().and_then(|i| app.ui.views.get_mut(i)) {
                    view.place(craft::ui::canvas::ViewCommands::FitOnScreen);
                }
            }
            let count = val.get("variations").and_then(Value::as_u64).unwrap_or(1);
            let label = if is_expand { "Generative Expand" } else { "Generative Fill" };
            app.ui.status = format!("{label} complete via Web Bridge ({count} variations).");
            app.ui.status_error = false;
        }
        Err(err) => {
            crate::notices::error(app, err);
        }
    }
}
