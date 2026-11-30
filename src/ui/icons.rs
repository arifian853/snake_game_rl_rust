use crate::ui::theme::Palette;
use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2};
use std::f32::consts::TAU;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IconKind {
    BackArrow,
    Sun,
    Moon,
    Play,
    Pause,
    StepNext,
    Close,
    Refresh,
}

/// Crisp vector circular icon button (SF Symbols aesthetic, zero font glyph issues across OSes).
pub fn icon_circle_button(
    ui: &mut egui::Ui,
    icon: IconKind,
    diameter: f32,
    active: bool,
    pal: &Palette,
    tooltip: &str,
) -> bool {
    let (rect, resp) = ui.allocate_exact_size(Vec2::splat(diameter), egui::Sense::click());
    let hovered = resp.hovered();

    let (fill, stroke_col, icon_col) = if active {
        (pal.sage, pal.sage, Color32::from_rgb(252, 250, 246))
    } else if hovered {
        (pal.pill_hover, pal.hairline, pal.ink_primary)
    } else {
        (pal.pill_fill, pal.hairline, pal.ink_secondary)
    };

    let painter = ui.painter();
    let r = diameter * 0.5;
    painter.circle_filled(rect.center(), r, fill);
    if !active {
        painter.circle_stroke(rect.center(), r - 0.5, Stroke::new(0.8_f32, stroke_col));
    }

    paint_icon(painter, rect.shrink(diameter * 0.27), icon, icon_col);

    resp.on_hover_text(tooltip).clicked()
}

/// Compact pill button with a leading crisp vector icon + non-wrapping label.
pub fn icon_capsule_button(
    ui: &mut egui::Ui,
    icon: IconKind,
    label: &str,
    selected: bool,
    pal: &Palette,
) -> bool {
    let font = egui::FontId::proportional(12.5);
    let measure = ui
        .painter()
        .layout_no_wrap(label.to_string(), font.clone(), pal.ink_primary);
    let icon_size = 13.0;
    let gap = 6.0;
    let pad_x = 12.0;
    let h = 28.0;
    let w = pad_x * 2.0 + icon_size + gap + measure.size().x;

    let (rect, resp) = ui.allocate_exact_size(Vec2::new(w, h), egui::Sense::click());
    let hovered = resp.hovered();

    let (fill, stroke, fg) = if selected {
        (pal.pill_active, Stroke::NONE, Color32::from_rgb(252, 250, 246))
    } else if hovered {
        (pal.pill_hover, Stroke::new(0.8_f32, pal.hairline), pal.ink_primary)
    } else {
        (pal.pill_fill, Stroke::new(0.8_f32, pal.hairline), pal.ink_primary)
    };

    let painter = ui.painter();
    painter.rect_filled(rect, egui::CornerRadius::same(14), fill);
    if stroke != Stroke::NONE {
        painter.rect_stroke(rect, egui::CornerRadius::same(14), stroke, egui::StrokeKind::Inside);
    }

    let icon_rect = Rect::from_center_size(
        Pos2::new(rect.left() + pad_x + icon_size * 0.5, rect.center().y),
        Vec2::splat(icon_size),
    );
    paint_icon(painter, icon_rect, icon, fg);

    let galley = painter.layout_no_wrap(label.to_string(), font, fg);
    let text_pos = Pos2::new(
        rect.left() + pad_x + icon_size + gap,
        rect.center().y - galley.size().y * 0.5,
    );
    painter.galley(text_pos, galley, fg);

    resp.clicked()
}

pub fn paint_icon(painter: &egui::Painter, rect: Rect, icon: IconKind, color: Color32) {
    let c = rect.center();
    let s = rect.width().min(rect.height()) * 0.5;
    let sw = (s * 0.24).clamp(1.3, 2.0);
    let stroke = Stroke::new(sw, color);

    match icon {
        IconKind::BackArrow => {
            // Clean Apple-style left arrow with stem + chevron
            let left = Pos2::new(c.x - s * 0.72, c.y);
            let right = Pos2::new(c.x + s * 0.72, c.y);
            let top = Pos2::new(c.x - s * 0.08, c.y - s * 0.62);
            let bot = Pos2::new(c.x - s * 0.08, c.y + s * 0.62);
            painter.line_segment([right, left], stroke);
            painter.line_segment([top, left], stroke);
            painter.line_segment([bot, left], stroke);
        }
        IconKind::Sun => {
            painter.circle_stroke(c, s * 0.42, stroke);
            for i in 0..8 {
                let ang = (i as f32 / 8.0) * TAU;
                let dir = Vec2::new(ang.cos(), ang.sin());
                painter.line_segment([c + dir * (s * 0.66), c + dir * (s * 0.94)], stroke);
            }
        }
        IconKind::Moon => {
            // Solid, smooth Apple-style crescent moon via exact circle-circle intersection strip
            let r_out = s * 0.88;
            let r_in = s * 0.74;
            // Inner cutout shifted up-right so crescent faces cleanly like SF Symbols `moon.fill`
            let offset = Vec2::new(s * 0.42, -s * 0.28);
            let d = offset.length();
            let dir = offset / d;
            let perp = Vec2::new(-dir.y, dir.x);

            // Distance along `dir` from origin to chord between the two circle intersections
            let a = (r_out * r_out - r_in * r_in + d * d) / (2.0 * d);
            let h = (r_out * r_out - a * a).max(0.0).sqrt();
            let p_top = dir * a + perp * h;
            let p_bot = dir * a - perp * h;

            let a_out_start = p_top.y.atan2(p_top.x);
            let mut a_out_end = p_bot.y.atan2(p_bot.x);
            // Walk the long way around the left/bottom side of the outer circle
            if a_out_end <= a_out_start {
                a_out_end += TAU;
            }

            let v_in_start = p_top - offset;
            let v_in_end = p_bot - offset;
            let a_in_start = v_in_start.y.atan2(v_in_start.x);
            let mut a_in_end = v_in_end.y.atan2(v_in_end.x);
            if a_in_end <= a_in_start {
                a_in_end += TAU;
            }

            let steps = 16usize;
            let mut mesh = egui::Mesh::default();
            for i in 0..=steps {
                let t = i as f32 / steps as f32;
                let ao = a_out_start + (a_out_end - a_out_start) * t;
                let ai = a_in_start + (a_in_end - a_in_start) * t;
                let po = c + Vec2::new(ao.cos(), ao.sin()) * r_out;
                let pi = c + offset + Vec2::new(ai.cos(), ai.sin()) * r_in;
                mesh.colored_vertex(po, color);
                mesh.colored_vertex(pi, color);
                if i < steps {
                    let base = (i * 2) as u32;
                    mesh.add_triangle(base, base + 1, base + 2);
                    mesh.add_triangle(base + 1, base + 3, base + 2);
                }
            }
            painter.add(egui::Shape::mesh(mesh));
        }
        IconKind::Play => {
            let p1 = Pos2::new(c.x - s * 0.45, c.y - s * 0.66);
            let p2 = Pos2::new(c.x + s * 0.72, c.y);
            let p3 = Pos2::new(c.x - s * 0.45, c.y + s * 0.66);
            painter.add(egui::Shape::convex_polygon(vec![p1, p2, p3], color, Stroke::NONE));
        }
        IconKind::Pause => {
            let w = (s * 0.34).max(2.0);
            let h = s * 1.24;
            let l = Rect::from_center_size(Pos2::new(c.x - s * 0.36, c.y), Vec2::new(w, h));
            let r = Rect::from_center_size(Pos2::new(c.x + s * 0.36, c.y), Vec2::new(w, h));
            painter.rect_filled(l, egui::CornerRadius::same(1), color);
            painter.rect_filled(r, egui::CornerRadius::same(1), color);
        }
        IconKind::StepNext => {
            let p1 = Pos2::new(c.x - s * 0.68, c.y - s * 0.56);
            let p2 = Pos2::new(c.x + s * 0.22, c.y);
            let p3 = Pos2::new(c.x - s * 0.68, c.y + s * 0.56);
            painter.add(egui::Shape::convex_polygon(vec![p1, p2, p3], color, Stroke::NONE));
            let bar = Rect::from_center_size(
                Pos2::new(c.x + s * 0.52, c.y),
                Vec2::new((s * 0.26).max(1.8), s * 1.12),
            );
            painter.rect_filled(bar, egui::CornerRadius::same(1), color);
        }
        IconKind::Close => {
            let d = s * 0.58;
            painter.line_segment([c + Vec2::new(-d, -d), c + Vec2::new(d, d)], stroke);
            painter.line_segment([c + Vec2::new(d, -d), c + Vec2::new(-d, d)], stroke);
        }
        IconKind::Refresh => {
            let mut pts = Vec::with_capacity(14);
            let steps = 12;
            let start = -0.35 * std::f32::consts::PI;
            let end = 1.30 * std::f32::consts::PI;
            for i in 0..=steps {
                let t = i as f32 / steps as f32;
                let a = start + (end - start) * t;
                pts.push(c + Vec2::new(a.cos(), a.sin()) * (s * 0.72));
            }
            painter.add(egui::Shape::line(pts, stroke));
            let tip = c + Vec2::new(start.cos(), start.sin()) * (s * 0.72);
            painter.line_segment([tip, tip + Vec2::new(-s * 0.42, -s * 0.08)], stroke);
            painter.line_segment([tip, tip + Vec2::new(s * 0.04, -s * 0.42)], stroke);
        }
    }
}
