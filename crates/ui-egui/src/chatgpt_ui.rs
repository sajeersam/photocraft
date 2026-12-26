//! Built-in ChatGPT (OpenAI) & Google Gemini AI plug-in UI:
//!
//! - **ChatGPT AI Settings…** (`plugin.chatgpt.settings`): OpenAI API key login/logout, model &
//!   quality selection, variation count, custom Base URL / Organization, and live connection test.
//! - **Gemini AI Settings…** (`plugin.gemini.settings`): Google Gemini API key login/logout, model
//!   & resolution (`1K`/`2K`/`4K`) selection, variation count, custom Base URL, and connection test.
//! - **Generative Fill** (`edit.generativeFill`): prompt modal for the active selection with a
//!   ChatGPT / Gemini provider switcher.
//! - **Generative Expand** (`edit.generativeExpand`): prompt modal for expanding the canvas from
//!   the Crop tool's Contextual Task Bar or the Edit menu with a ChatGPT / Gemini provider switcher.
//!
//! Network calls run on a background worker thread on native builds so the canvas stays responsive,
//! and land their variations as a non-destructive Generative Layer once finished.

use serde_json::{Value, json};

use photocraft_engine::chatgpt::{self, ChatGptConfig, ConnectionStatus};
use photocraft_engine::gemini::{self, GeminiConfig};
use photocraft_engine::generative_cmds::{self, AiProvider, PreparedGenerativeJob};
use photocraft_engine::local_ai;
use photocraft_engine::web_bridge::{self, WebBridgeTarget};

use crate::PhotocraftApp;

/// What generative operation the open prompt modal will submit.
#[derive(Clone, Debug)]
pub(crate) enum PromptKind {
    Fill,
    Expand { x: i32, y: i32, width: u32, height: u32, delete_cropped: bool, from_crop: bool },
}

/// Open Generative Fill / Expand prompt modal state.
#[derive(Clone, Debug)]
pub(crate) struct PromptDialog {
    pub kind: PromptKind,
    pub provider: AiProvider,
    pub web_target: WebBridgeTarget,
    pub prompt: String,
    pub variations: u8,
    pub quality: String,
    pub image_size: String,
    pub error: Option<String>,
}

#[cfg(not(target_arch = "wasm32"))]
struct PendingJob {
    job: PreparedGenerativeJob,
    rx: std::sync::mpsc::Receiver<Result<Vec<photocraft_raster::Surface>, String>>,
}

/// UI state and background workers owned by [`PhotocraftApp`] for built-in AI plug-ins.
pub(crate) struct State {
    pub(crate) settings_open: bool,
    api_key_input: String,
    show_api_key: bool,
    base_url_input: String,
    model_input: String,
    quality_input: String,
    variations_input: u8,
    org_input: String,
    settings_status: Option<(bool, String)>,
    #[cfg(not(target_arch = "wasm32"))]
    test_rx: Option<std::sync::mpsc::Receiver<Result<ConnectionStatus, String>>>,

    pub(crate) gemini_settings_open: bool,
    gemini_api_key_input: String,
    show_gemini_key: bool,
    gemini_base_url_input: String,
    gemini_model_input: String,
    gemini_size_input: String,
    gemini_variations_input: u8,
    gemini_status: Option<(bool, String)>,
    #[cfg(not(target_arch = "wasm32"))]
    gemini_test_rx: Option<std::sync::mpsc::Receiver<Result<ConnectionStatus, String>>>,

    pub(crate) free_ai: crate::ai_free_ui::FreeAiState,

    pub(crate) prompt_dialog: Option<PromptDialog>,
    #[cfg(not(target_arch = "wasm32"))]
    pending_job: Option<PendingJob>,
}

impl Default for State {
    fn default() -> Self {
        let cfg = chatgpt::config();
        let gcfg = gemini::config();
        Self {
            settings_open: false,
            api_key_input: cfg.api_key,
            show_api_key: false,
            base_url_input: cfg.base_url,
            model_input: cfg.model,
            quality_input: cfg.quality,
            variations_input: cfg.variations,
            org_input: cfg.organization,
            settings_status: None,
            #[cfg(not(target_arch = "wasm32"))]
            test_rx: None,

            gemini_settings_open: false,
            gemini_api_key_input: gcfg.api_key,
            show_gemini_key: false,
            gemini_base_url_input: gcfg.base_url,
            gemini_model_input: gcfg.model,
            gemini_size_input: gcfg.image_size,
            gemini_variations_input: gcfg.variations,
            gemini_status: None,
            #[cfg(not(target_arch = "wasm32"))]
            gemini_test_rx: None,

            free_ai: crate::ai_free_ui::FreeAiState::default(),

            prompt_dialog: None,
            #[cfg(not(target_arch = "wasm32"))]
            pending_job: None,
        }
    }
}

/// Whether any built-in AI modal dialog is currently open.
pub(crate) fn dialog_open(app: &PhotocraftApp) -> bool {
    app.chatgpt.settings_open
        || app.chatgpt.gemini_settings_open
        || app.chatgpt.prompt_dialog.is_some()
        || crate::ai_free_ui::dialog_open(&app.chatgpt.free_ai)
}

/// Opens the ChatGPT AI Settings / Login dialog populated with the current configuration.
pub(crate) fn open_settings(app: &mut PhotocraftApp) -> Value {
    let cfg = chatgpt::config();
    app.chatgpt.api_key_input = cfg.api_key;
    app.chatgpt.show_api_key = false;
    app.chatgpt.base_url_input = cfg.base_url;
    app.chatgpt.model_input = cfg.model;
    app.chatgpt.quality_input = cfg.quality;
    app.chatgpt.variations_input = cfg.variations;
    app.chatgpt.org_input = cfg.organization;
    app.chatgpt.settings_status = None;
    app.chatgpt.settings_open = true;
    json!({"dialog": "chatgpt.settings"})
}

/// Opens the Google Gemini AI Settings / Login dialog populated with the current configuration.
pub(crate) fn open_gemini_settings(app: &mut PhotocraftApp) -> Value {
    let cfg = gemini::config();
    app.chatgpt.gemini_api_key_input = cfg.api_key;
    app.chatgpt.show_gemini_key = false;
    app.chatgpt.gemini_base_url_input = cfg.base_url;
    app.chatgpt.gemini_model_input = cfg.model;
    app.chatgpt.gemini_size_input = cfg.image_size;
    app.chatgpt.gemini_variations_input = cfg.variations;
    app.chatgpt.gemini_status = None;
    app.chatgpt.gemini_settings_open = true;
    json!({"dialog": "gemini.settings"})
}

fn new_prompt_dialog(kind: PromptKind) -> PromptDialog {
    let provider = AiProvider::default_active();
    let cfg = chatgpt::config();
    let gcfg = gemini::config();
    let lcfg = local_ai::config();
    let wcfg = web_bridge::config();
    let variations = match provider {
        AiProvider::ChatGpt => cfg.variations,
        AiProvider::Gemini => gcfg.variations,
        AiProvider::LocalAi => lcfg.variations,
        AiProvider::WebBridge => 1,
    };
    PromptDialog {
        kind,
        provider,
        web_target: wcfg.target,
        prompt: String::new(),
        variations,
        quality: cfg.quality,
        image_size: gcfg.image_size,
        error: None,
    }
}

/// Opens the Generative Fill dialog for the active selection.
pub(crate) fn open_fill_dialog(app: &mut PhotocraftApp) -> Result<Value, String> {
    generative_cmds::fill_enabled(&app.session)?;
    app.chatgpt.prompt_dialog = Some(new_prompt_dialog(PromptKind::Fill));
    Ok(json!({"dialog": "chatgpt.generativeFill"}))
}

/// Opens the Generative Expand dialog using the Crop tool's current frame (or a default outward
/// expansion when the crop frame does not yet extend beyond the canvas).
pub(crate) fn open_expand_from_crop(app: &mut PhotocraftApp) -> Result<Value, String> {
    generative_cmds::expand_enabled(&app.session)?;
    let st = app.session.active().ok_or_else(|| "no document open".to_string())?;
    let (doc_w, doc_h) = (st.doc.size.width, st.doc.size.height);
    let delete_cropped = app.ui.tool_options.crop.delete_pixels;

    let (x, y, width, height, from_crop) = if let Some(frame) = app.canvas_tools.crop.tool.frame() {
        let r = frame.rect;
        let rx = r.x0.round() as i32;
        let ry = r.y0.round() as i32;
        let rw = r.width().round().max(1.0) as u32;
        let rh = r.height().round().max(1.0) as u32;
        let extends = rx < 0 || ry < 0 || rx.saturating_add(rw as i32) > doc_w as i32 || ry.saturating_add(rh as i32) > doc_h as i32;
        if extends {
            (rx, ry, rw, rh, true)
        } else {
            let pad_x = ((doc_w / 6).max(32)) as i32;
            let pad_y = ((doc_h / 6).max(32)) as i32;
            (-pad_x, -pad_y, doc_w.saturating_add((pad_x * 2) as u32), doc_h.saturating_add((pad_y * 2) as u32), false)
        }
    } else {
        let pad_x = ((doc_w / 6).max(32)) as i32;
        let pad_y = ((doc_h / 6).max(32)) as i32;
        (-pad_x, -pad_y, doc_w.saturating_add((pad_x * 2) as u32), doc_h.saturating_add((pad_y * 2) as u32), false)
    };

    app.chatgpt.prompt_dialog = Some(new_prompt_dialog(PromptKind::Expand { x, y, width, height, delete_cropped, from_crop }));
    Ok(json!({"dialog": "chatgpt.generativeExpand"}))
}

/// Polls background connection tests and generative image jobs once per frame.
pub(crate) fn tick(app: &mut PhotocraftApp, ctx: &egui::Context) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        poll_test_rx(&mut app.chatgpt.test_rx, &mut app.chatgpt.settings_status, ctx);
        poll_test_rx(&mut app.chatgpt.gemini_test_rx, &mut app.chatgpt.gemini_status, ctx);
        crate::ai_free_ui::tick(app, ctx);
        poll_pending_job(app, ctx);
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (app, ctx);
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn poll_test_rx(
    slot: &mut Option<std::sync::mpsc::Receiver<Result<ConnectionStatus, String>>>,
    status_slot: &mut Option<(bool, String)>,
    ctx: &egui::Context,
) {
    let Some(rx) = slot.as_ref() else { return };
    match rx.try_recv() {
        Ok(Ok(status)) => {
            *status_slot = Some((true, status.message));
            *slot = None;
            ctx.request_repaint();
        }
        Ok(Err(err)) => {
            *status_slot = Some((false, err));
            *slot = None;
            ctx.request_repaint();
        }
        Err(std::sync::mpsc::TryRecvError::Empty) => {
            ctx.request_repaint();
        }
        Err(std::sync::mpsc::TryRecvError::Disconnected) => {
            *status_slot = Some((false, "Connection test ended unexpectedly.".into()));
            *slot = None;
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn poll_pending_job(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let finished = match app.chatgpt.pending_job.as_ref() {
        None => return,
        Some(pending) => match pending.rx.try_recv() {
            Ok(outcome) => Some(outcome),
            Err(std::sync::mpsc::TryRecvError::Empty) => {
                ctx.request_repaint();
                return;
            }
            Err(std::sync::mpsc::TryRecvError::Disconnected) => Some(Err("AI generation worker stopped unexpectedly.".into())),
        },
    };
    let Some(outcome) = finished else { return };
    let Some(pending) = app.chatgpt.pending_job.take() else { return };
    let provider_name = pending.job.provider().label();
    match outcome {
        Ok(variations) => {
            let is_expand = matches!(pending.job.kind, generative_cmds::GenerativeJobKind::Expand { .. });
            let applied = app.with_document(pending.job.doc_id, |app| {
                generative_cmds::apply_generative_result(&mut app.session, &pending.job, variations).map_err(|e| e.to_string())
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
                    app.ui.status = format!("{label} complete with {provider_name} ({count} variations).");
                    app.ui.status_error = false;
                }
                Err(err) => {
                    crate::notices::error(app, err);
                }
            }
        }
        Err(err) => {
            crate::notices::error(app, err);
        }
    }
    ctx.request_repaint();
}

/// Draws open AI plug-in dialogs and the non-blocking generation progress pill.
pub(crate) fn show(app: &mut PhotocraftApp, ctx: &egui::Context) {
    show_settings_dialog(app, ctx);
    show_gemini_settings_dialog(app, ctx);
    crate::ai_free_ui::show(app, ctx);
    show_prompt_dialog(app, ctx);
    show_busy_banner(app, ctx);
}

fn draft_config(state: &State) -> ChatGptConfig {
    ChatGptConfig {
        api_key: state.api_key_input.clone(),
        base_url: state.base_url_input.clone(),
        model: state.model_input.clone(),
        quality: state.quality_input.clone(),
        variations: state.variations_input,
        organization: state.org_input.clone(),
    }
    .sanitized()
}

fn draft_gemini_config(state: &State) -> GeminiConfig {
    GeminiConfig {
        api_key: state.gemini_api_key_input.clone(),
        base_url: state.gemini_base_url_input.clone(),
        model: state.gemini_model_input.clone(),
        image_size: state.gemini_size_input.clone(),
        variations: state.gemini_variations_input,
    }
    .sanitized()
}

fn start_connection_test(app: &mut PhotocraftApp, cfg: ChatGptConfig) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let (tx, rx) = std::sync::mpsc::channel();
        app.chatgpt.settings_status = Some((true, tl!("Testing OpenAI API connection…").to_string()));
        app.chatgpt.test_rx = Some(rx);
        std::thread::spawn(move || {
            let _ = tx.send(chatgpt::test_connection(&cfg));
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        app.chatgpt.settings_status = Some((false, chatgpt::test_connection(&cfg).err().unwrap_or_default()));
    }
}

fn start_gemini_connection_test(app: &mut PhotocraftApp, cfg: GeminiConfig) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let (tx, rx) = std::sync::mpsc::channel();
        app.chatgpt.gemini_status = Some((true, tl!("Testing Google Gemini API connection…").to_string()));
        app.chatgpt.gemini_test_rx = Some(rx);
        std::thread::spawn(move || {
            let _ = tx.send(gemini::test_connection(&cfg));
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        app.chatgpt.gemini_status = Some((false, gemini::test_connection(&cfg).err().unwrap_or_default()));
    }
}

enum SettingsAction {
    None,
    Save,
    Test,
    Logout,
    Cancel,
}

fn show_settings_dialog(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if !app.chatgpt.settings_open {
        return;
    }
    let mut keep_open = true;
    let mut action = SettingsAction::None;

    egui::Window::new(tl!("ChatGPT AI Settings"))
        .id(egui::Id::unique("photocraft-chatgpt-settings"))
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
        .default_width(440.0)
        .open(&mut keep_open)
        .show(ctx, |ui| {
            action = render_settings_body(ui, &mut app.chatgpt);
        });

    if !keep_open || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        app.chatgpt.settings_open = false;
        return;
    }

    match action {
        SettingsAction::None => {}
        SettingsAction::Cancel => {
            app.chatgpt.settings_open = false;
        }
        SettingsAction::Save => {
            let cfg = draft_config(&app.chatgpt);
            match chatgpt::set_config(cfg, true) {
                Ok(saved) => {
                    app.ui.status = if saved.is_logged_in() {
                        format!("ChatGPT AI plug-in saved (connected, model {}).", saved.model)
                    } else {
                        "ChatGPT AI plug-in settings saved (not signed in).".into()
                    };
                    app.ui.status_error = false;
                    app.chatgpt.settings_open = false;
                }
                Err(err) => {
                    app.chatgpt.settings_status = Some((false, err));
                }
            }
        }
        SettingsAction::Test => {
            let cfg = draft_config(&app.chatgpt);
            start_connection_test(app, cfg);
        }
        SettingsAction::Logout => match chatgpt::logout(true) {
            Ok(_) => {
                app.chatgpt.api_key_input.clear();
                app.chatgpt.settings_status = Some((true, tl!("Signed out. Saved OpenAI API key cleared.").to_string()));
            }
            Err(err) => {
                app.chatgpt.settings_status = Some((false, err));
            }
        },
    }
}

fn show_gemini_settings_dialog(app: &mut PhotocraftApp, ctx: &egui::Context) {
    if !app.chatgpt.gemini_settings_open {
        return;
    }
    let mut keep_open = true;
    let mut action = SettingsAction::None;

    egui::Window::new(tl!("Gemini AI Settings"))
        .id(egui::Id::unique("photocraft-gemini-settings"))
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
        .default_width(460.0)
        .open(&mut keep_open)
        .show(ctx, |ui| {
            action = render_gemini_settings_body(ui, &mut app.chatgpt);
        });

    if !keep_open || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        app.chatgpt.gemini_settings_open = false;
        return;
    }

    match action {
        SettingsAction::None => {}
        SettingsAction::Cancel => {
            app.chatgpt.gemini_settings_open = false;
        }
        SettingsAction::Save => {
            let cfg = draft_gemini_config(&app.chatgpt);
            match gemini::set_config(cfg, true) {
                Ok(saved) => {
                    app.ui.status = if saved.is_logged_in() {
                        format!("Gemini AI plug-in saved (connected, model {}).", saved.model)
                    } else {
                        "Gemini AI plug-in settings saved (not signed in).".into()
                    };
                    app.ui.status_error = false;
                    app.chatgpt.gemini_settings_open = false;
                }
                Err(err) => {
                    app.chatgpt.gemini_status = Some((false, err));
                }
            }
        }
        SettingsAction::Test => {
            let cfg = draft_gemini_config(&app.chatgpt);
            start_gemini_connection_test(app, cfg);
        }
        SettingsAction::Logout => match gemini::logout(true) {
            Ok(_) => {
                app.chatgpt.gemini_api_key_input.clear();
                app.chatgpt.gemini_status = Some((true, tl!("Signed out. Saved Gemini API key cleared.").to_string()));
            }
            Err(err) => {
                app.chatgpt.gemini_status = Some((false, err));
            }
        },
    }
}

fn render_settings_body(ui: &mut egui::Ui, state: &mut State) -> SettingsAction {
    let current = chatgpt::config();
    let testing = is_testing_chatgpt(state);

    ui.horizontal(|ui| {
        ui.label(tl!("Status:"));
        if let Some(key) = current.effective_api_key() {
            let masked = chatgpt::mask_api_key(&key);
            let source = if current.using_env_key() { " (OPENAI_API_KEY)" } else { "" };
            ui.colored_label(egui::Color32::from_rgb(76, 175, 80), format!("Signed in ({masked}){source}"));
        } else {
            ui.colored_label(egui::Color32::from_rgb(230, 162, 60), tl!("Not signed in"));
        }
    });
    ui.add_space(6.0);

    ui.label(tl!("OpenAI API Key (official Images API for Generative Fill & Expand):"));
    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut state.api_key_input)
                .password(!state.show_api_key)
                .desired_width(330.0)
                .hint_text("sk-..."),
        );
        let toggle_label = if state.show_api_key { tl!("Hide") } else { tl!("Show") };
        if ui.button(toggle_label).clicked() {
            state.show_api_key = !state.show_api_key;
        }
    });
    ui.small(tl!("Stored privately in your OS config folder (0600 permissions on Unix). Create a key at platform.openai.com/api-keys."));
    ui.add_space(8.0);

    render_model_controls(ui, &mut state.model_input, &mut state.quality_input, &mut state.variations_input);
    ui.add_space(6.0);

    egui::CollapsingHeader::new(tl!("Advanced (Base URL & Organization)")).default_open(false).show(ui, |ui| {
        egui::Grid::new("chatgpt-advanced-grid").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
            ui.label(tl!("Base URL:"));
            ui.add(egui::TextEdit::singleline(&mut state.base_url_input).desired_width(280.0).hint_text(chatgpt::DEFAULT_BASE_URL));
            ui.end_row();
            ui.label(tl!("Organization:"));
            ui.add(egui::TextEdit::singleline(&mut state.org_input).desired_width(280.0).hint_text(tl!("Optional (org-...)")));
            ui.end_row();
        });
    });

    render_status_and_footer(ui, &state.settings_status, testing, current.is_logged_in() && !current.using_env_key())
}

fn render_gemini_settings_body(ui: &mut egui::Ui, state: &mut State) -> SettingsAction {
    let current = gemini::config();
    let testing = is_testing_gemini(state);

    ui.horizontal(|ui| {
        ui.label(tl!("Status:"));
        if let Some(key) = current.effective_api_key() {
            let masked = chatgpt::mask_api_key(&key);
            let source = if current.using_env_key() { " (GEMINI_API_KEY)" } else { "" };
            ui.colored_label(egui::Color32::from_rgb(76, 175, 80), format!("Signed in ({masked}){source}"));
        } else {
            ui.colored_label(egui::Color32::from_rgb(230, 162, 60), tl!("Not signed in"));
        }
    });
    ui.add_space(6.0);

    ui.label(tl!("Google Gemini API Key (Google AI Studio Images API for Generative Fill & Expand):"));
    ui.horizontal(|ui| {
        ui.add(
            egui::TextEdit::singleline(&mut state.gemini_api_key_input)
                .password(!state.show_gemini_key)
                .desired_width(350.0)
                .hint_text("AIza..."),
        );
        let toggle_label = if state.show_gemini_key { tl!("Hide") } else { tl!("Show") };
        if ui.button(toggle_label).clicked() {
            state.show_gemini_key = !state.show_gemini_key;
        }
    });
    ui.small(tl!("Stored privately in your OS config folder (0600 permissions on Unix). Create a key at aistudio.google.com/apikey."));
    ui.add_space(8.0);

    render_gemini_model_controls(ui, &mut state.gemini_model_input, &mut state.gemini_size_input, &mut state.gemini_variations_input);
    ui.add_space(6.0);

    egui::CollapsingHeader::new(tl!("Advanced (Base URL)")).default_open(false).show(ui, |ui| {
        egui::Grid::new("gemini-advanced-grid").num_columns(2).spacing([8.0, 6.0]).show(ui, |ui| {
            ui.label(tl!("Base URL:"));
            ui.add(egui::TextEdit::singleline(&mut state.gemini_base_url_input).desired_width(300.0).hint_text(gemini::DEFAULT_BASE_URL));
            ui.end_row();
        });
    });

    render_status_and_footer(ui, &state.gemini_status, testing, current.is_logged_in() && !current.using_env_key())
}

fn render_status_and_footer(ui: &mut egui::Ui, status: &Option<(bool, String)>, testing: bool, can_logout: bool) -> SettingsAction {
    let mut action = SettingsAction::None;
    if let Some((ok, msg)) = status {
        ui.add_space(6.0);
        let color = if *ok { egui::Color32::from_rgb(76, 175, 80) } else { egui::Color32::from_rgb(229, 83, 75) };
        ui.colored_label(color, msg);
    }

    ui.add_space(10.0);
    ui.separator();
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        if ui.add_enabled(!testing, egui::Button::new(tl!("Test Connection"))).clicked() {
            action = SettingsAction::Test;
        }
        if can_logout && ui.button(tl!("Sign Out")).clicked() {
            action = SettingsAction::Logout;
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if ui.button(tl!("Save")).clicked() {
                action = SettingsAction::Save;
            }
            if ui.button(tl!("Cancel")).clicked() {
                action = SettingsAction::Cancel;
            }
        });
    });
    action
}

fn render_model_controls(ui: &mut egui::Ui, model: &mut String, quality: &mut String, variations: &mut u8) {
    egui::Grid::new("chatgpt-model-grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
        ui.label(tl!("Model:"));
        ui.horizontal_wrapped(|ui| {
            for &candidate in chatgpt::MODELS {
                ui.selectable_value(model, candidate.to_string(), candidate);
            }
        });
        ui.end_row();

        ui.label(tl!("Quality:"));
        ui.horizontal_wrapped(|ui| {
            for &candidate in chatgpt::QUALITIES {
                ui.selectable_value(quality, candidate.to_string(), candidate);
            }
        });
        ui.end_row();

        ui.label(tl!("Variations:"));
        ui.horizontal(|ui| {
            for n in chatgpt::MIN_VARIATIONS..=chatgpt::MAX_VARIATIONS {
                ui.selectable_value(variations, n, n.to_string());
            }
        });
        ui.end_row();
    });
}

fn render_gemini_model_controls(ui: &mut egui::Ui, model: &mut String, image_size: &mut String, variations: &mut u8) {
    egui::Grid::new("gemini-model-grid").num_columns(2).spacing([10.0, 6.0]).show(ui, |ui| {
        ui.label(tl!("Model:"));
        ui.vertical(|ui| {
            ui.horizontal_wrapped(|ui| {
                for &candidate in gemini::MODELS {
                    ui.selectable_value(model, candidate.to_string(), candidate);
                }
            });
            ui.add(egui::TextEdit::singleline(model).desired_width(300.0).hint_text(gemini::DEFAULT_MODEL));
        });
        ui.end_row();

        ui.label(tl!("Resolution:"));
        ui.horizontal_wrapped(|ui| {
            for &candidate in gemini::IMAGE_SIZES {
                ui.selectable_value(image_size, candidate.to_string(), candidate);
            }
        });
        ui.end_row();

        ui.label(tl!("Variations:"));
        ui.horizontal(|ui| {
            for n in chatgpt::MIN_VARIATIONS..=chatgpt::MAX_VARIATIONS {
                ui.selectable_value(variations, n, n.to_string());
            }
        });
        ui.end_row();
    });
}

fn is_testing_chatgpt(state: &State) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        state.test_rx.is_some()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = state;
        false
    }
}

fn is_testing_gemini(state: &State) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        state.gemini_test_rx.is_some()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = state;
        false
    }
}

fn is_generating(state: &State) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        state.pending_job.is_some()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = state;
        false
    }
}

enum PromptAction {
    None,
    Submit,
    OpenSettings(AiProvider),
    Cancel,
}

fn show_prompt_dialog(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let Some(dialog) = app.chatgpt.prompt_dialog.as_ref() else { return };
    let title = match dialog.kind {
        PromptKind::Fill => tl!("Generative Fill (AI)"),
        PromptKind::Expand { .. } => tl!("Generative Expand (AI)"),
    };
    let doc_size = app.session.active().map(|st| (st.doc.size.width, st.doc.size.height));
    let busy = is_generating(&app.chatgpt);

    let mut keep_open = true;
    let mut action = PromptAction::None;

    egui::Window::new(title)
        .id(egui::Id::unique("photocraft-chatgpt-prompt"))
        .collapsible(false)
        .resizable(false)
        .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
        .default_width(480.0)
        .open(&mut keep_open)
        .show(ctx, |ui| {
            if let Some(dialog) = app.chatgpt.prompt_dialog.as_mut() {
                action = render_prompt_body(ui, dialog, doc_size, busy);
            }
        });

    if !keep_open || ctx.input(|i| i.key_pressed(egui::Key::Escape)) {
        app.chatgpt.prompt_dialog = None;
        return;
    }

    match action {
        PromptAction::None => {}
        PromptAction::Cancel => {
            app.chatgpt.prompt_dialog = None;
        }
        PromptAction::OpenSettings(AiProvider::WebBridge) => {
            crate::ai_free_ui::open_web_bridge_settings(app);
        }
        PromptAction::OpenSettings(AiProvider::LocalAi) => {
            crate::ai_free_ui::open_local_ai_settings(app);
        }
        PromptAction::OpenSettings(AiProvider::ChatGpt) => {
            open_settings(app);
        }
        PromptAction::OpenSettings(AiProvider::Gemini) => {
            open_gemini_settings(app);
        }
        PromptAction::Submit => {
            submit_prompt_dialog(app, ctx);
        }
    }
}

fn render_prompt_body(ui: &mut egui::Ui, dialog: &mut PromptDialog, doc_size: Option<(u32, u32)>, busy: bool) -> PromptAction {
    let mut action = PromptAction::None;

    ui.horizontal_wrapped(|ui| {
        ui.label(tl!("AI Provider:"));
        ui.selectable_value(&mut dialog.provider, AiProvider::WebBridge, tl!("Web Bridge (Free)"));
        ui.selectable_value(&mut dialog.provider, AiProvider::LocalAi, tl!("Local AI (Free)"));
        ui.selectable_value(&mut dialog.provider, AiProvider::ChatGpt, tl!("ChatGPT (API)"));
        ui.selectable_value(&mut dialog.provider, AiProvider::Gemini, tl!("Gemini (API)"));
    });
    ui.add_space(6.0);

    let logged_in = dialog.provider.is_logged_in();
    if let Some(open_settings) = render_provider_banner(ui, dialog, logged_in) {
        return open_settings;
    }

    render_expand_fields(ui, &mut dialog.kind, doc_size);

    let hint = match dialog.kind {
        PromptKind::Fill => tl!("Describe what to generate (or leave empty to seamlessly fill/remove)…"),
        PromptKind::Expand { .. } => tl!("Describe how to extend the scene (or leave empty to expand naturally)…"),
    };
    ui.label(tl!("Prompt (optional):"));
    ui.add(egui::TextEdit::multiline(&mut dialog.prompt).desired_rows(3).desired_width(450.0).hint_text(hint));
    ui.add_space(6.0);

    render_provider_options(ui, dialog);

    if let Some(err) = &dialog.error {
        ui.add_space(6.0);
        ui.colored_label(egui::Color32::from_rgb(229, 83, 75), err);
    }

    ui.add_space(8.0);
    ui.separator();
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        if ui.button(tl!("Settings…")).clicked() {
            action = PromptAction::OpenSettings(dialog.provider);
        }
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            let can_run = logged_in && !busy;
            let submit_label = if dialog.provider == AiProvider::WebBridge { tl!("Open Web Bridge") } else { tl!("Generate") };
            let submit_shortcut = can_run && ui.input(|i| i.modifiers.command && i.key_pressed(egui::Key::Enter));
            if ui.add_enabled(can_run, egui::Button::new(submit_label)).clicked() || submit_shortcut {
                action = PromptAction::Submit;
            }
            if ui.button(tl!("Cancel")).clicked() {
                action = PromptAction::Cancel;
            }
        });
    });
    action
}

fn render_provider_banner(ui: &mut egui::Ui, dialog: &mut PromptDialog, logged_in: bool) -> Option<PromptAction> {
    if !logged_in {
        let (warn, btn) = match dialog.provider {
            AiProvider::ChatGpt => (tl!("Sign in with your OpenAI API key to use ChatGPT API."), tl!("Open ChatGPT AI Settings…")),
            AiProvider::Gemini => (tl!("Sign in with your Google Gemini API key to use Gemini API."), tl!("Open Gemini AI Settings…")),
            AiProvider::LocalAi => (tl!("Configure your Local AI server URL (ComfyUI / Automatic1111)."), tl!("Open Local AI Settings…")),
            AiProvider::WebBridge => return None,
        };
        ui.colored_label(egui::Color32::from_rgb(230, 162, 60), warn);
        ui.add_space(4.0);
        if ui.button(btn).clicked() {
            return Some(PromptAction::OpenSettings(dialog.provider));
        }
        ui.add_space(8.0);
        ui.separator();
        return None;
    }

    match dialog.provider {
        AiProvider::WebBridge => {
            ui.colored_label(
                egui::Color32::from_rgb(76, 175, 80),
                tl!("Free — uses your existing ChatGPT Go or Gemini Pro browser account (no API key needed)."),
            );
            ui.horizontal_wrapped(|ui| {
                ui.label(tl!("Browser AI:"));
                ui.selectable_value(&mut dialog.web_target, WebBridgeTarget::ChatGpt, tl!("ChatGPT Go / Web"));
                ui.selectable_value(&mut dialog.web_target, WebBridgeTarget::Gemini, tl!("Gemini Pro / Web"));
                ui.selectable_value(&mut dialog.web_target, WebBridgeTarget::Custom, tl!("Custom"));
            });
            ui.add_space(6.0);
        }
        AiProvider::LocalAi => {
            let lcfg = local_ai::config();
            ui.colored_label(
                egui::Color32::from_rgb(76, 175, 80),
                format!("Local AI: {} ({})", lcfg.backend.label(), lcfg.base_url),
            );
            ui.add_space(4.0);
        }
        AiProvider::ChatGpt | AiProvider::Gemini => {}
    }
    None
}

fn render_provider_options(ui: &mut egui::Ui, dialog: &mut PromptDialog) {
    if dialog.provider == AiProvider::WebBridge {
        ui.small(tl!("Next: PhotoCraft copies the magenta-guided image, opens your browser, and lets you paste 1–4 results back."));
        return;
    }
    ui.horizontal_wrapped(|ui| {
        ui.label(tl!("Variations:"));
        for n in chatgpt::MIN_VARIATIONS..=chatgpt::MAX_VARIATIONS {
            ui.selectable_value(&mut dialog.variations, n, n.to_string());
        }
        ui.add_space(10.0);
        match dialog.provider {
            AiProvider::ChatGpt => {
                ui.label(tl!("Quality:"));
                for &candidate in chatgpt::QUALITIES {
                    ui.selectable_value(&mut dialog.quality, candidate.to_string(), candidate);
                }
            }
            AiProvider::Gemini => {
                ui.label(tl!("Resolution:"));
                for &candidate in gemini::IMAGE_SIZES {
                    ui.selectable_value(&mut dialog.image_size, candidate.to_string(), candidate);
                }
            }
            AiProvider::LocalAi | AiProvider::WebBridge => {}
        }
    });
}

fn render_expand_fields(ui: &mut egui::Ui, kind: &mut PromptKind, doc_size: Option<(u32, u32)>) {
    let PromptKind::Expand { x, y, width, height, from_crop, .. } = kind else { return };
    let (dw, dh) = doc_size.unwrap_or((0, 0));
    ui.label(format!("Canvas: {dw} × {dh} px  →  {width} × {height} px"));
    if !*from_crop {
        ui.small(tl!("Tip: drag the Crop frame outside the canvas edges to pick exact expansion bounds."));
        let mut left = (-*x).max(0) as u32;
        let mut top = (-*y).max(0) as u32;
        let mut right = (*width as i64 - (dw as i64 - *x as i64)).max(0) as u32;
        let mut bottom = (*height as i64 - (dh as i64 - *y as i64)).max(0) as u32;
        ui.horizontal(|ui| {
            ui.label(tl!("L:"));
            ui.add(egui::DragValue::new(&mut left).range(0..=4096).suffix(" px"));
            ui.label(tl!("R:"));
            ui.add(egui::DragValue::new(&mut right).range(0..=4096).suffix(" px"));
            ui.label(tl!("T:"));
            ui.add(egui::DragValue::new(&mut top).range(0..=4096).suffix(" px"));
            ui.label(tl!("B:"));
            ui.add(egui::DragValue::new(&mut bottom).range(0..=4096).suffix(" px"));
        });
        *x = -(left as i32);
        *y = -(top as i32);
        *width = dw.saturating_add(left).saturating_add(right).max(1);
        *height = dh.saturating_add(top).saturating_add(bottom).max(1);
    }
    ui.add_space(6.0);
}

fn submit_prompt_dialog(app: &mut PhotocraftApp, ctx: &egui::Context) {
    let Some(dialog) = app.chatgpt.prompt_dialog.clone() else { return };
    let prepared = match dialog.kind {
        PromptKind::Fill => {
            let params = json!({
                "provider": dialog.provider.id(),
                "webTarget": dialog.web_target.id(),
                "prompt": dialog.prompt,
                "variations": dialog.variations,
                "quality": dialog.quality,
                "imageSize": dialog.image_size,
            });
            generative_cmds::prepare_generative_fill(&app.session, &params)
        }
        PromptKind::Expand { x, y, width, height, delete_cropped, .. } => {
            let params = json!({
                "provider": dialog.provider.id(),
                "webTarget": dialog.web_target.id(),
                "x": x,
                "y": y,
                "width": width,
                "height": height,
                "deleteCroppedPixels": delete_cropped,
                "prompt": dialog.prompt,
                "variations": dialog.variations,
                "quality": dialog.quality,
                "imageSize": dialog.image_size,
            });
            generative_cmds::prepare_generative_expand(&app.session, &params)
        }
    };

    let job = match prepared {
        Ok(job) => job,
        Err(err) => {
            if let Some(d) = app.chatgpt.prompt_dialog.as_mut() {
                d.error = Some(err.to_string());
            }
            return;
        }
    };

    app.chatgpt.prompt_dialog = None;
    if job.provider() == AiProvider::WebBridge {
        crate::ai_free_ui::start_web_bridge_session(app, ctx, job);
    } else {
        spawn_generative_job(app, ctx, job);
    }
}

fn spawn_generative_job(app: &mut PhotocraftApp, ctx: &egui::Context, job: PreparedGenerativeJob) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let label = match job.kind {
            generative_cmds::GenerativeJobKind::Fill => "Generative Fill",
            generative_cmds::GenerativeJobKind::Expand { .. } => "Generative Expand",
        };
        app.ui.status = format!("Running {label} with {} ({})…", job.provider().label(), job.model());
        app.ui.status_error = false;
        let worker_job = job.clone();
        let (tx, rx) = std::sync::mpsc::channel();
        app.chatgpt.pending_job = Some(PendingJob { job, rx });
        std::thread::spawn(move || {
            let _ = tx.send(generative_cmds::run_prepared_job(&worker_job));
        });
        ctx.request_repaint();
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (job, ctx);
        crate::notices::error(app, "AI Generative Fill / Expand requires the native desktop build of PhotoCraft.".into());
    }
}

fn show_busy_banner(app: &PhotocraftApp, ctx: &egui::Context) {
    #[cfg(not(target_arch = "wasm32"))]
    if let Some(pending) = app.chatgpt.pending_job.as_ref() {
        let provider = pending.job.provider().label();
        let label = match pending.job.kind {
            generative_cmds::GenerativeJobKind::Fill => format!("Generating fill with {provider}…"),
            generative_cmds::GenerativeJobKind::Expand { .. } => format!("Expanding image with {provider}…"),
        };
        egui::Area::new(egui::Id::unique("photocraft-chatgpt-busy"))
            .anchor(egui::Align2::CENTER_BOTTOM, egui::vec2(0.0, -48.0))
            .order(egui::Order::Foreground)
            .show(ctx, |ui| {
                egui::Frame::popup(ui.style()).show(ui, |ui| {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(label);
                    });
                });
            });
    }
    #[cfg(target_arch = "wasm32")]
    let _ = (app, ctx);
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::PhotocraftApp;

    #[test]
    fn settings_and_generative_dialogs_open_from_menus() {
        let mut app = PhotocraftApp::new(photocraft_engine::Session::new(), crate::Services::default());
        let ctx = app.ctx().clone();

        // Filter › Plug-ins contains all four built-in AI settings items.
        let rows = crate::menus::menu_rows(&app);
        assert!(rows.iter().any(|r| r.command.id == "plugin.webbridge.settings" && r.path == ["Filter", "Plug-ins"]));
        assert!(rows.iter().any(|r| r.command.id == "plugin.localai.settings" && r.path == ["Filter", "Plug-ins"]));
        assert!(rows.iter().any(|r| r.command.id == "plugin.chatgpt.settings" && r.path == ["Filter", "Plug-ins"]));
        assert!(rows.iter().any(|r| r.command.id == "plugin.gemini.settings" && r.path == ["Filter", "Plug-ins"]));

        let reply = crate::menus::invoke(&mut app, &ctx, "plugin.webbridge.settings", json!({})).unwrap();
        assert_eq!(reply["dialog"], "webbridge.settings");
        assert!(app.dialog_open());
        app.chatgpt.free_ai.web_settings_open = false;

        let reply = crate::menus::invoke(&mut app, &ctx, "plugin.localai.settings", json!({})).unwrap();
        assert_eq!(reply["dialog"], "localai.settings");
        assert!(app.dialog_open());
        app.chatgpt.free_ai.local_settings_open = false;

        let reply = crate::menus::invoke(&mut app, &ctx, "plugin.chatgpt.settings", json!({})).unwrap();
        assert_eq!(reply["dialog"], "chatgpt.settings");
        assert!(app.dialog_open());
        app.chatgpt.settings_open = false;

        let reply = crate::menus::invoke(&mut app, &ctx, "plugin.gemini.settings", json!({})).unwrap();
        assert_eq!(reply["dialog"], "gemini.settings");
        assert!(app.dialog_open());
        app.chatgpt.gemini_settings_open = false;

        // With a document + selection, Edit › AI Fill… opens the Generative Fill prompt dialog.
        app.run("file.new", json!({"width": 64, "height": 48})).unwrap();
        assert!(!crate::menus::is_enabled(&app, "edit.generativeFill"), "disabled without selection");
        assert!(crate::menus::is_enabled(&app, "edit.generativeExpand"), "enabled on RGB document");

        app.run("select.rect", json!({"x": 8, "y": 8, "width": 24, "height": 24})).unwrap();
        assert!(crate::menus::is_enabled(&app, "edit.generativeFill"));
        let reply = crate::menus::invoke(&mut app, &ctx, "edit.generativeFill", json!({})).unwrap();
        assert_eq!(reply["dialog"], "chatgpt.generativeFill");
        assert!(app.dialog_open());
        app.chatgpt.prompt_dialog = None;

        // Edit › Generative Expand… opens the Generative Expand prompt dialog.
        let reply = crate::menus::invoke(&mut app, &ctx, "edit.generativeExpand", json!({})).unwrap();
        assert_eq!(reply["dialog"], "chatgpt.generativeExpand");
        assert!(app.dialog_open());
    }
}
