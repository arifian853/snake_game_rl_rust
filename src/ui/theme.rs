use crate::ui::shader;
use eframe::egui::{self, Color32, CornerRadius, Margin, Stroke, Vec2};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThemeMode {
    Light, // Default: Warm Beige Soft Editorial
    Dark,  // Calm Warm Espresso Charcoal
}

impl ThemeMode {
    pub fn toggle(self) -> Self {
        match self {
            ThemeMode::Light => ThemeMode::Dark,
            ThemeMode::Dark => ThemeMode::Light,
        }
    }
}

/// Calm, subtle editorial color palette designed for serene learning in both Warm Beige & Dark mode.
#[derive(Debug, Clone, Copy)]
pub struct Palette {
    pub is_dark: bool,
    pub ink_primary: Color32,
    pub ink_secondary: Color32,
    pub ink_muted: Color32,

    pub board_well: Color32,
    pub board_grid: Color32,
    pub board_border: Color32,

    pub obstacle_fill: Color32,
    pub obstacle_highlight: Color32,

    pub snake_head: Color32,
    pub snake_tail: Color32,
    pub food: Color32,

    pub sage: Color32,       // Calm positive / safe / active
    pub terracotta: Color32, // Calm danger / negative
    pub ochre: Color32,      // Calm explore / warning
    pub slate_blue: Color32, // Calm neural / analytical accent

    pub pill_fill: Color32,
    pub pill_hover: Color32,
    pub pill_active: Color32,
    pub hairline: Color32,
    pub inset_well: Color32,
}

impl Palette {
    pub fn for_mode(mode: ThemeMode) -> Self {
        match mode {
            ThemeMode::Light => Self {
                is_dark: false,
                ink_primary: Color32::from_rgb(35, 31, 27),
                ink_secondary: Color32::from_rgb(94, 86, 77),
                ink_muted: Color32::from_rgb(138, 129, 118),

                board_well: Color32::from_rgba_unmultiplied(248, 243, 234, 215),
                board_grid: Color32::from_rgba_unmultiplied(84, 72, 58, 44),
                board_border: Color32::from_rgba_unmultiplied(84, 72, 58, 58),

                obstacle_fill: Color32::from_rgb(198, 189, 176),
                obstacle_highlight: Color32::from_rgb(224, 217, 206),

                snake_head: Color32::from_rgb(54, 110, 88),
                snake_tail: Color32::from_rgb(122, 168, 146),
                food: Color32::from_rgb(198, 92, 74),

                sage: Color32::from_rgb(56, 118, 94),
                terracotta: Color32::from_rgb(196, 86, 70),
                ochre: Color32::from_rgb(184, 128, 52),
                slate_blue: Color32::from_rgb(76, 110, 145),

                pill_fill: Color32::from_rgba_unmultiplied(64, 54, 42, 14),
                pill_hover: Color32::from_rgba_unmultiplied(64, 54, 42, 26),
                pill_active: Color32::from_rgb(54, 110, 88),
                hairline: Color32::from_rgba_unmultiplied(64, 54, 42, 32),
                inset_well: Color32::from_rgba_unmultiplied(74, 62, 48, 16),
            },
            ThemeMode::Dark => Self {
                is_dark: true,
                ink_primary: Color32::from_rgb(242, 236, 228),
                ink_secondary: Color32::from_rgb(176, 167, 156),
                ink_muted: Color32::from_rgb(124, 116, 107),

                board_well: Color32::from_rgba_unmultiplied(28, 26, 23, 218),
                board_grid: Color32::from_rgba_unmultiplied(240, 230, 216, 15),
                board_border: Color32::from_rgba_unmultiplied(240, 230, 216, 30),

                obstacle_fill: Color32::from_rgb(66, 61, 56),
                obstacle_highlight: Color32::from_rgb(90, 84, 77),

                snake_head: Color32::from_rgb(96, 178, 145),
                snake_tail: Color32::from_rgb(62, 118, 96),
                food: Color32::from_rgb(222, 116, 98),

                sage: Color32::from_rgb(96, 178, 145),
                terracotta: Color32::from_rgb(222, 116, 98),
                ochre: Color32::from_rgb(218, 164, 88),
                slate_blue: Color32::from_rgb(124, 164, 204),

                pill_fill: Color32::from_rgba_unmultiplied(245, 238, 228, 16),
                pill_hover: Color32::from_rgba_unmultiplied(245, 238, 228, 28),
                pill_active: Color32::from_rgb(96, 178, 145),
                hairline: Color32::from_rgba_unmultiplied(245, 238, 228, 30),
                inset_well: Color32::from_rgba_unmultiplied(12, 11, 10, 125),
            },
        }
    }
}

/// Loads clean native OS sans-serif typography (SF Pro / Helvetica Neue / Segoe UI / DejaVu)
/// with graceful fallback to built-in egui fonts.
pub fn install_native_fonts(ctx: &egui::Context) {
    let candidates = [
        // macOS Apple system sans-serif
        "/System/Library/Fonts/SFNS.ttf",
        "/System/Library/Fonts/SFCompact.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        // Windows
        "C:\\Windows\\Fonts\\segoeui.ttf",
        // Linux
        "/usr/share/fonts/truetype/inter/Inter-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    ];

    for path_str in candidates {
        let p = Path::new(path_str);
        if let Ok(bytes) = std::fs::read(p) {
            let mut fonts = egui::FontDefinitions::default();
            fonts.font_data.insert(
                "native_sans".to_owned(),
                std::sync::Arc::new(egui::FontData::from_owned(bytes)),
            );
            fonts
                .families
                .entry(egui::FontFamily::Proportional)
                .or_default()
                .insert(0, "native_sans".to_owned());
            ctx.set_fonts(fonts);
            break;
        }
    }
}

pub fn apply_editorial_theme(ctx: &egui::Context, pal: &Palette) {
    let mut style = (*ctx.style()).clone();
    style.spacing.item_spacing = Vec2::new(8.0, 8.0);
    style.spacing.button_padding = Vec2::new(12.0, 6.0);
    style.spacing.slider_width = 148.0;

    let mut visuals = if pal.is_dark {
        egui::Visuals::dark()
    } else {
        egui::Visuals::light()
    };

    visuals.window_fill = Color32::TRANSPARENT;
    visuals.panel_fill = Color32::TRANSPARENT;
    visuals.override_text_color = Some(pal.ink_primary);
    visuals.extreme_bg_color = pal.inset_well;
    visuals.faint_bg_color = pal.pill_fill;

    visuals.selection.bg_fill = Color32::from_rgba_unmultiplied(
        pal.sage.r(),
        pal.sage.g(),
        pal.sage.b(),
        68,
    );
    visuals.selection.stroke = Stroke::new(1.0_f32, pal.sage);

    visuals.widgets.noninteractive.bg_fill = pal.inset_well;
    visuals.widgets.noninteractive.bg_stroke = Stroke::new(1.0_f32, pal.hairline);
    visuals.widgets.noninteractive.corner_radius = CornerRadius::same(10);
    visuals.widgets.noninteractive.fg_stroke = Stroke::new(1.0_f32, pal.ink_secondary);

    visuals.widgets.inactive.bg_fill = pal.pill_fill;
    visuals.widgets.inactive.weak_bg_fill = pal.pill_fill;
    visuals.widgets.inactive.bg_stroke = Stroke::new(1.0_f32, pal.hairline);
    visuals.widgets.inactive.corner_radius = CornerRadius::same(11);
    visuals.widgets.inactive.fg_stroke = Stroke::new(1.0_f32, pal.ink_primary);

    visuals.widgets.hovered.bg_fill = pal.pill_hover;
    visuals.widgets.hovered.weak_bg_fill = pal.pill_hover;
    visuals.widgets.hovered.bg_stroke = Stroke::new(1.0_f32, pal.hairline);
    visuals.widgets.hovered.corner_radius = CornerRadius::same(11);
    visuals.widgets.hovered.fg_stroke = Stroke::new(1.1_f32, pal.ink_primary);

    visuals.widgets.active.bg_fill = pal.sage;
    visuals.widgets.active.weak_bg_fill = pal.sage;
    visuals.widgets.active.bg_stroke = Stroke::new(1.0_f32, pal.sage);
    visuals.widgets.active.corner_radius = CornerRadius::same(11);
    visuals.widgets.active.fg_stroke = Stroke::new(1.2_f32, Color32::WHITE);

    style.visuals = visuals;
    ctx.set_style(style);
}

/// Renders a real GPU-refracted Liquid Glass floating container (single layer — never stack glass on glass).
pub fn liquid_glass_box<R>(
    ui: &mut egui::Ui,
    screen_rect: egui::Rect,
    radius: f32,
    margin: Margin,
    time: f32,
    pal: &Palette,
    tint_alpha: f32,
    add_contents: impl FnOnce(&mut egui::Ui) -> R,
) -> egui::InnerResponse<R> {
    let bg_idx = ui.painter().add(egui::Shape::Noop);
    let inner = egui::Frame::NONE
        .inner_margin(margin)
        .show(ui, add_contents);

    let rect = inner.response.rect;
    let shape = shader::build_liquid_glass_shape(
        rect,
        screen_rect,
        radius,
        time,
        pal.is_dark,
        tint_alpha,
        1.0,
    );
    ui.painter().set(bg_idx, shape);

    inner
}

/// Calm capsule button for floating Liquid Glass toolbars (never wraps or overflows).
pub fn capsule_button(ui: &mut egui::Ui, label: &str, selected: bool, pal: &Palette) -> bool {
    let font = egui::FontId::proportional(12.5);
    let measure = ui
        .painter()
        .layout_no_wrap(label.to_string(), font.clone(), pal.ink_primary);
    let pad_x = 12.0;
    let h = 28.0;
    let w = (measure.size().x + pad_x * 2.0).max(36.0);

    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), egui::Sense::click());
    let hovered = resp.hovered();

    let (fill, text_col, stroke) = if selected {
        (
            pal.pill_active,
            Color32::from_rgb(252, 250, 246),
            Stroke::NONE,
        )
    } else if hovered {
        (
            pal.pill_hover,
            pal.ink_primary,
            Stroke::new(0.8_f32, pal.hairline),
        )
    } else {
        (
            pal.pill_fill,
            pal.ink_primary,
            Stroke::new(0.8_f32, pal.hairline),
        )
    };

    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(14), fill);
    if stroke != Stroke::NONE {
        painter.rect_stroke(rect, CornerRadius::same(14), stroke, egui::StrokeKind::Inside);
    }
    let galley = painter.layout_no_wrap(label.to_string(), font, text_col);
    let text_pos = egui::pos2(
        rect.center().x - galley.size().x * 0.5,
        rect.center().y - galley.size().y * 0.5,
    );
    painter.galley(text_pos, galley, text_col);

    resp.clicked()
}

/// Primary accent call-to-action pill (e.g. "Mulai Latihan", "Simpan").
pub fn primary_capsule(ui: &mut egui::Ui, label: &str, pal: &Palette) -> bool {
    let font = egui::FontId::proportional(13.0);
    let fg = Color32::from_rgb(252, 250, 246);
    let galley = ui.painter().layout_no_wrap(label.to_string(), font, fg);
    let w = (galley.size().x + 32.0).max(100.0);
    let h = 34.0;

    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), egui::Sense::click());
    let fill = if resp.hovered() {
        Color32::from_rgb(
            pal.sage.r().saturating_add(12),
            pal.sage.g().saturating_add(12),
            pal.sage.b().saturating_add(12),
        )
    } else {
        pal.sage
    };

    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(17), fill);
    let text_pos = egui::pos2(
        rect.center().x - galley.size().x * 0.5,
        rect.center().y - galley.size().y * 0.5,
    );
    painter.galley(text_pos, galley, fg);

    resp.clicked()
}

/// Ghost quiet text button inside glass bars (never wraps).
pub fn quiet_button(ui: &mut egui::Ui, label: &str, pal: &Palette) -> bool {
    let font = egui::FontId::proportional(12.5);
    let measure = ui
        .painter()
        .layout_no_wrap(label.to_string(), font.clone(), pal.ink_secondary);
    let w = measure.size().x + 16.0;
    let h = 28.0;

    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), egui::Sense::click());
    let painter = ui.painter();
    if resp.hovered() {
        painter.rect_filled(rect, CornerRadius::same(12), pal.pill_fill);
    }
    let fg = if resp.hovered() {
        pal.ink_primary
    } else {
        pal.ink_secondary
    };
    let galley = painter.layout_no_wrap(label.to_string(), font, fg);
    let text_pos = egui::pos2(
        rect.center().x - galley.size().x * 0.5,
        rect.center().y - galley.size().y * 0.5,
    );
    painter.galley(text_pos, galley, fg);

    resp.clicked()
}
