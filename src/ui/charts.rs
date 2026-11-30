use crate::trainer::{DeathBreakdown, EpisodePoint};
use crate::ui::theme::Palette;
use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, Stroke, StrokeKind, Vec2};
use std::collections::VecDeque;

pub fn draw_learning_chart(ui: &mut egui::Ui, history: &VecDeque<EpisodePoint>, pal: &Palette) {
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new("Kurva Belajar")
                .size(13.5)
                .strong()
                .color(pal.ink_primary),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            legend_dot(ui, "Eksplorasi (ε)", pal.ochre, pal);
            legend_dot(ui, "Rata-rata", pal.sage, pal);
            legend_dot(ui, "Skor", pal.slate_blue, pal);
        });
    });
    ui.add_space(5.0);

    let avail_w = ui.available_width().max(200.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, 138.0), egui::Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, CornerRadius::same(12), pal.inset_well);
    painter.rect_stroke(
        rect,
        CornerRadius::same(12),
        Stroke::new(0.8_f32, pal.hairline),
        StrokeKind::Inside,
    );

    if history.len() < 2 {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "Grafik muncul setelah beberapa episode latihan.",
            egui::FontId::proportional(11.5),
            pal.ink_muted,
        );
        return;
    }

    let plot = rect.shrink2(Vec2::new(28.0, 16.0));
    let max_score = history
        .iter()
        .map(|p| (p.score as f32).max(p.rolling_avg))
        .fold(5.0_f32, f32::max);

    for i in 0..=3 {
        let frac = i as f32 / 3.0;
        let y = plot.bottom() - frac * plot.height();
        painter.line_segment(
            [Pos2::new(plot.left(), y), Pos2::new(plot.right(), y)],
            Stroke::new(0.6_f32, pal.hairline),
        );
        painter.text(
            Pos2::new(plot.left() - 4.0, y),
            egui::Align2::RIGHT_CENTER,
            format!("{:.0}", frac * max_score),
            egui::FontId::monospace(8.8),
            pal.ink_muted,
        );
    }

    let n = history.len();
    let x_for = |i: usize| -> f32 {
        plot.left() + (i as f32 / (n - 1).max(1) as f32) * plot.width()
    };
    let y_score = |v: f32| -> f32 { plot.bottom() - (v / max_score).clamp(0.0, 1.0) * plot.height() };
    let y_eps = |e: f32| -> f32 { plot.bottom() - e.clamp(0.0, 1.0) * plot.height() };

    let raw_pts: Vec<Pos2> = history
        .iter()
        .enumerate()
        .map(|(i, p)| Pos2::new(x_for(i), y_score(p.score as f32)))
        .collect();
    painter.add(egui::Shape::line(
        raw_pts,
        Stroke::new(
            1.0_f32,
            Color32::from_rgba_unmultiplied(pal.slate_blue.r(), pal.slate_blue.g(), pal.slate_blue.b(), 85),
        ),
    ));

    let eps_pts: Vec<Pos2> = history
        .iter()
        .enumerate()
        .map(|(i, p)| Pos2::new(x_for(i), y_eps(p.epsilon)))
        .collect();
    painter.add(egui::Shape::line(
        eps_pts,
        Stroke::new(
            1.2_f32,
            Color32::from_rgba_unmultiplied(pal.ochre.r(), pal.ochre.g(), pal.ochre.b(), 150),
        ),
    ));

    let avg_pts: Vec<Pos2> = history
        .iter()
        .enumerate()
        .map(|(i, p)| Pos2::new(x_for(i), y_score(p.rolling_avg)))
        .collect();
    painter.add(egui::Shape::line(avg_pts, Stroke::new(2.0_f32, pal.sage)));

    if let (Some(first), Some(last)) = (history.front(), history.back()) {
        painter.text(
            Pos2::new(plot.left(), rect.bottom() - 2.0),
            egui::Align2::LEFT_BOTTOM,
            format!("Ep {}", first.episode),
            egui::FontId::monospace(8.5),
            pal.ink_muted,
        );
        painter.text(
            Pos2::new(plot.right(), rect.bottom() - 2.0),
            egui::Align2::RIGHT_BOTTOM,
            format!("Ep {}", last.episode),
            egui::FontId::monospace(8.5),
            pal.ink_muted,
        );
    }
}

pub fn draw_loss_chart(ui: &mut egui::Ui, history: &VecDeque<EpisodePoint>, label: &str, pal: &Palette) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(label).size(12.5).strong().color(pal.ink_primary));
        if let Some(last) = history.back() {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!("{:.4}", last.avg_loss))
                        .size(10.5)
                        .monospace()
                        .color(pal.ink_muted),
                );
            });
        }
    });
    ui.add_space(4.0);

    let avail_w = ui.available_width().max(200.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, 72.0), egui::Sense::hover());
    let painter = ui.painter_at(rect);

    painter.rect_filled(rect, CornerRadius::same(10), pal.inset_well);
    painter.rect_stroke(
        rect,
        CornerRadius::same(10),
        Stroke::new(0.8_f32, pal.hairline),
        StrokeKind::Inside,
    );

    if history.len() < 2 {
        return;
    }

    let plot = rect.shrink2(Vec2::new(10.0, 8.0));
    let max_loss = history.iter().map(|p| p.avg_loss).fold(0.05_f32, f32::max);
    let n = history.len();

    let pts: Vec<Pos2> = history
        .iter()
        .enumerate()
        .map(|(i, p)| {
            let x = plot.left() + (i as f32 / (n - 1).max(1) as f32) * plot.width();
            let y = plot.bottom() - (p.avg_loss / max_loss).clamp(0.0, 1.0) * plot.height();
            Pos2::new(x, y)
        })
        .collect();

    painter.add(egui::Shape::line(pts, Stroke::new(1.7_f32, pal.slate_blue)));
}

pub fn draw_death_breakdown(ui: &mut egui::Ui, deaths: &DeathBreakdown, pal: &Palette) {
    let total = deaths.total();
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new("Penyebab Berhenti")
                .size(12.5)
                .strong()
                .color(pal.ink_primary),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(format!("{total} episode"))
                    .size(10.5)
                    .color(pal.ink_muted),
            );
        });
    });
    ui.add_space(4.0);

    let w = ui.available_width().max(120.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 7.0), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(4), pal.inset_well);

    if total > 0 {
        let segs = [
            (deaths.wall, pal.terracotta),
            (deaths.self_col, pal.slate_blue),
            (deaths.starvation, pal.ochre),
            (deaths.victory, pal.sage),
        ];
        let mut cursor = rect.left();
        for (cnt, col) in segs {
            if cnt == 0 {
                continue;
            }
            let sw = rect.width() * (cnt as f32 / total as f32);
            painter.rect_filled(
                Rect::from_min_size(Pos2::new(cursor, rect.top()), Vec2::new(sw, rect.height())),
                CornerRadius::same(3),
                col,
            );
            cursor += sw;
        }
    }

    let pct = |v: u64| -> f32 {
        if total == 0 { 0.0 } else { (v as f32 / total as f32) * 100.0 }
    };

    ui.add_space(3.0);
    ui.horizontal_wrapped(|ui| {
        legend_dot(ui, &format!("Dinding {:.0}%", pct(deaths.wall)), pal.terracotta, pal);
        legend_dot(ui, &format!("Badan {:.0}%", pct(deaths.self_col)), pal.slate_blue, pal);
        legend_dot(ui, &format!("Loop {:.0}%", pct(deaths.starvation)), pal.ochre, pal);
        if deaths.victory > 0 {
            legend_dot(ui, &format!("Penuh {}", deaths.victory), pal.sage, pal);
        }
    });
}

fn legend_dot(ui: &mut egui::Ui, label: &str, color: Color32, pal: &Palette) {
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 4.0;
        let (r, _) = ui.allocate_exact_size(Vec2::splat(6.5), egui::Sense::hover());
        ui.painter().circle_filled(r.center(), 3.0, color);
        ui.label(egui::RichText::new(label).size(10.0).color(pal.ink_muted));
    });
}
