use crate::env::{Direction, Point, ScenarioKind};
use crate::trainer::{AppMode, SimulationEngine};
use crate::ui::theme::Palette;
use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, Stroke, StrokeKind, Vec2};

/// Renders the calm, spacious Content-Layer Snake Arena directly on the canvas (no glass-on-glass).
pub fn draw_snake_board(
    ui: &mut egui::Ui,
    sim: &SimulationEngine,
    pal: &Palette,
    time_secs: f32,
    ambient_only: bool,
) {
    let avail = ui.available_size();
    let cols = sim.env.width as f32;
    let rows = sim.env.height as f32;

    let pad = if ambient_only { 24.0 } else { 18.0 };
    let cell_size = ((avail.x - pad * 2.0) / cols)
        .min((avail.y - pad * 2.0) / rows)
        .clamp(10.0, 38.0);
    let board_w = cell_size * cols;
    let board_h = cell_size * rows;

    let (outer_rect, _) = ui.allocate_exact_size(avail, egui::Sense::hover());
    let board_rect = Rect::from_center_size(outer_rect.center(), Vec2::new(board_w, board_h));

    let painter = ui.painter_at(outer_rect);

    // Soft elevated paper/charcoal arena well
    let well_rect = board_rect.expand(8.0);
    let well_alpha = if ambient_only {
        if pal.is_dark { 90 } else { 105 }
    } else {
        pal.board_well.a()
    };
    let well_col = Color32::from_rgba_unmultiplied(
        pal.board_well.r(),
        pal.board_well.g(),
        pal.board_well.b(),
        well_alpha,
    );

    // Subtle elevation shadow under board
    if !ambient_only {
        let shadow_col = if pal.is_dark {
            Color32::from_rgba_unmultiplied(0, 0, 0, 82)
        } else {
            Color32::from_rgba_unmultiplied(72, 58, 42, 26)
        };
        painter.rect_filled(
            well_rect.translate(Vec2::new(0.0, 6.0)).expand(2.0),
            CornerRadius::same(22),
            shadow_col,
        );
    }

    painter.rect_filled(well_rect, CornerRadius::same(20), well_col);
    painter.rect_stroke(
        well_rect,
        CornerRadius::same(20),
        Stroke::new(1.0_f32, pal.board_border),
        StrokeKind::Inside,
    );

    // Whisper-soft reactive border ring on eat / collision
    if !ambient_only && sim.last_eat_flash > 0.01 {
        let a = (sim.last_eat_flash * 110.0) as u8;
        painter.rect_stroke(
            well_rect.expand(1.5),
            CornerRadius::same(21),
            Stroke::new(
                2.0_f32,
                Color32::from_rgba_unmultiplied(pal.sage.r(), pal.sage.g(), pal.sage.b(), a),
            ),
            StrokeKind::Inside,
        );
    } else if !ambient_only && sim.last_death_flash > 0.01 {
        let a = (sim.last_death_flash * 125.0) as u8;
        painter.rect_stroke(
            well_rect.expand(1.5),
            CornerRadius::same(21),
            Stroke::new(
                2.0_f32,
                Color32::from_rgba_unmultiplied(
                    pal.terracotta.r(),
                    pal.terracotta.g(),
                    pal.terracotta.b(),
                    a,
                ),
            ),
            StrokeKind::Inside,
        );
    }

    let cell_rect = |pt: Point| -> Rect {
        let min = Pos2::new(
            board_rect.left() + pt.x as f32 * cell_size,
            board_rect.top() + pt.y as f32 * cell_size,
        );
        Rect::from_min_size(min, Vec2::splat(cell_size))
    };

    // Delicate editorial grid lines
    for x in 1..sim.env.width {
        let px = board_rect.left() + x as f32 * cell_size;
        painter.line_segment(
            [Pos2::new(px, board_rect.top()), Pos2::new(px, board_rect.bottom())],
            Stroke::new(0.6_f32, pal.board_grid),
        );
    }
    for y in 1..sim.env.height {
        let py = board_rect.top() + y as f32 * cell_size;
        painter.line_segment(
            [Pos2::new(board_rect.left(), py), Pos2::new(board_rect.right(), py)],
            Stroke::new(0.6_f32, pal.board_grid),
        );
    }

    // 1. Stone Obstacles (for Obstacles scenario)
    for &obs_pt in &sim.env.obstacles {
        let r = cell_rect(obs_pt).shrink(1.5);
        painter.rect_filled(r, CornerRadius::same(6), pal.obstacle_fill);
        let top_cap = Rect::from_min_size(
            r.min + Vec2::new(2.0, 1.5),
            Vec2::new((r.width() - 4.0).max(1.0), (r.height() * 0.28).max(1.5)),
        );
        painter.rect_filled(top_cap, CornerRadius::same(4), pal.obstacle_highlight);
    }

    // 2. Optional subtle Food Vector & RL Sensor Radar (only in active arena)
    if !ambient_only && sim.show_food_vector {
        let head_c = cell_rect(sim.env.head()).center();
        let food_c = cell_rect(sim.env.food).center();
        draw_dashed_line(
            &painter,
            head_c,
            food_c,
            5.0,
            5.0,
            Stroke::new(
                1.2_f32,
                Color32::from_rgba_unmultiplied(pal.ochre.r(), pal.ochre.g(), pal.ochre.b(), 110),
            ),
        );
    }

    if !ambient_only && sim.show_sensors {
        let obs = &sim.current_obs;
        let head_c = cell_rect(sim.env.head()).center();
        let probes = [
            (obs.probe_straight, obs.danger_straight, obs.trap_straight, obs.space_straight),
            (obs.probe_right, obs.danger_right, obs.trap_right, obs.space_right),
            (obs.probe_left, obs.danger_left, obs.trap_left, obs.space_left),
        ];

        for (pt, danger, trap, space) in probes {
            let color = if danger {
                pal.terracotta
            } else if trap {
                pal.ochre
            } else {
                pal.sage
            };

            let pr = cell_rect(pt);
            let target_c = pr.center();

            painter.line_segment(
                [head_c, target_c],
                Stroke::new(
                    1.6_f32,
                    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 105),
                ),
            );

            if sim.env.is_in_bounds(pt) {
                painter.rect_filled(
                    pr.shrink(2.5),
                    CornerRadius::same(6),
                    Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 30),
                );
                painter.rect_stroke(
                    pr.shrink(2.5),
                    CornerRadius::same(6),
                    Stroke::new(
                        1.0_f32,
                        Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 125),
                    ),
                    StrokeKind::Inside,
                );
                if cell_size >= 20.0 && !danger {
                    painter.text(
                        target_c,
                        egui::Align2::CENTER_CENTER,
                        format!("{:.0}%", space * 100.0),
                        egui::FontId::proportional((cell_size * 0.30).max(8.5)),
                        Color32::from_rgba_unmultiplied(color.r(), color.g(), color.b(), 200),
                    );
                }
            } else {
                let clamped = Pos2::new(
                    target_c.x.clamp(board_rect.left() + 4.0, board_rect.right() - 4.0),
                    target_c.y.clamp(board_rect.top() + 4.0, board_rect.bottom() - 4.0),
                );
                painter.circle_filled(clamped, 3.8, pal.terracotta);
            }
        }
    }

    // 3. Calm Terracotta Food Orb
    let food_c = cell_rect(sim.env.food).center();
    let pulse = (time_secs * 3.2).sin() * 0.5 + 0.5;
    let base_r = cell_size * 0.34;
    let alpha_scale = if ambient_only { 0.45 } else { 1.0 };

    painter.circle_filled(
        food_c,
        base_r * (1.55 + pulse * 0.25),
        Color32::from_rgba_unmultiplied(
            pal.food.r(),
            pal.food.g(),
            pal.food.b(),
            (32.0 * alpha_scale) as u8,
        ),
    );
    painter.circle_filled(
        food_c,
        base_r,
        Color32::from_rgba_unmultiplied(
            pal.food.r(),
            pal.food.g(),
            pal.food.b(),
            (255.0 * alpha_scale) as u8,
        ),
    );
    painter.circle_filled(
        food_c + Vec2::new(-base_r * 0.28, -base_r * 0.28),
        base_r * 0.25,
        Color32::from_rgba_unmultiplied(255, 252, 245, (175.0 * alpha_scale) as u8),
    );

    // 4. Botanical Sage Gradient Snake Body
    let len = sim.env.snake.len().max(1);
    for (rev_i, &pt) in sim.env.snake.iter().rev().enumerate() {
        let idx_from_head = len - 1 - rev_i;
        let t = idx_from_head as f32 / len as f32;

        let r = lerp_u8(pal.snake_head.r(), pal.snake_tail.r(), t);
        let g = lerp_u8(pal.snake_head.g(), pal.snake_tail.g(), t);
        let b = lerp_u8(pal.snake_head.b(), pal.snake_tail.b(), t);
        let seg_col = Color32::from_rgba_unmultiplied(r, g, b, (255.0 * alpha_scale) as u8);

        let shrink = if idx_from_head == 0 {
            1.4
        } else {
            2.0 + t * 2.0
        };
        let rect = cell_rect(pt).shrink(shrink.min(cell_size * 0.28));
        let radius = (rect.width() * 0.36).max(3.5);

        painter.rect_filled(rect, CornerRadius::same(radius as u8), seg_col);

        // Soft organic sheen on top of each segment
        let sheen = Rect::from_min_size(
            rect.min + Vec2::new(2.0, 1.5),
            Vec2::new((rect.width() - 4.0).max(1.0), (rect.height() * 0.30).max(1.5)),
        );
        painter.rect_filled(
            sheen,
            CornerRadius::same((radius * 0.6) as u8),
            Color32::from_rgba_unmultiplied(
                255,
                252,
                246,
                (if idx_from_head == 0 { 68.0 } else { 32.0 } * alpha_scale) as u8,
            ),
        );

        if idx_from_head == 0 {
            let c = rect.center();
            let off = rect.width() * 0.22;
            let fwd = rect.width() * 0.16;
            let (e1, e2) = match sim.env.direction {
                Direction::Right => (c + Vec2::new(fwd, -off), c + Vec2::new(fwd, off)),
                Direction::Left => (c + Vec2::new(-fwd, -off), c + Vec2::new(-fwd, off)),
                Direction::Up => (c + Vec2::new(-off, -fwd), c + Vec2::new(off, -fwd)),
                Direction::Down => (c + Vec2::new(-off, fwd), c + Vec2::new(off, fwd)),
            };
            let eye_r = (cell_size * 0.10).clamp(1.6, 3.4);
            let eye_col = Color32::from_rgba_unmultiplied(
                250,
                247,
                240,
                (235.0 * alpha_scale) as u8,
            );
            painter.circle_filled(e1, eye_r, eye_col);
            painter.circle_filled(e2, eye_r, eye_col);
        }
    }

    // 5. AI Hint Arrow in Manual Mode (only when a trained advisor model is selected)
    if !ambient_only
        && sim.mode == AppMode::Manual
        && sim.has_trained_advisor
        && sim.show_ai_hint_in_manual
        && !sim.env.game_over
    {
        if let Some(dec) = &sim.last_decision {
            let hint_dir = sim.env.direction.apply(dec.action);
            let hint_pt = sim.env.head().step(hint_dir);
            if sim.env.is_in_bounds(hint_pt) {
                let hc = cell_rect(sim.env.head()).center();
                let tc = cell_rect(hint_pt).center();
                painter.arrow(hc, (tc - hc) * 0.85, Stroke::new(2.2_f32, pal.slate_blue));
            }
        }
    }

    // 6. Calm Manual Game Over Card
    if !ambient_only && sim.mode == AppMode::Manual && sim.env.game_over {
        let overlay = Rect::from_center_size(board_rect.center(), Vec2::new(290.0, 124.0));
        let card_bg = if pal.is_dark {
            Color32::from_rgba_unmultiplied(28, 26, 24, 235)
        } else {
            Color32::from_rgba_unmultiplied(252, 248, 241, 240)
        };
        painter.rect_filled(overlay, CornerRadius::same(18), card_bg);
        painter.rect_stroke(
            overlay,
            CornerRadius::same(18),
            Stroke::new(1.0_f32, pal.board_border),
            StrokeKind::Inside,
        );
        painter.text(
            overlay.center_top() + Vec2::new(0.0, 28.0),
            egui::Align2::CENTER_CENTER,
            "Permainan Selesai",
            egui::FontId::proportional(19.0),
            pal.ink_primary,
        );
        let reason_txt = sim
            .last_death_reason
            .map(|r| r.label())
            .unwrap_or("Selesai");
        painter.text(
            overlay.center() + Vec2::new(0.0, 4.0),
            egui::Align2::CENTER_CENTER,
            format!("Skor {} · {}", sim.env.score, reason_txt),
            egui::FontId::proportional(13.0),
            pal.ink_secondary,
        );
        painter.text(
            overlay.center_bottom() + Vec2::new(0.0, -24.0),
            egui::Align2::CENTER_CENTER,
            "Tekan Spasi atau R untuk main lagi",
            egui::FontId::proportional(11.5),
            pal.sage,
        );
    }
}

/// Compact mini-map preview for the Scenario picker step.
pub fn draw_scenario_preview(ui: &mut egui::Ui, scenario: ScenarioKind, pal: &Palette) {
    let (w, h) = scenario.dimensions();
    let preview_size = Vec2::new(68.0, 46.0);
    let (rect, _) = ui.allocate_exact_size(preview_size, egui::Sense::hover());
    let painter = ui.painter();

    painter.rect_filled(rect, CornerRadius::same(8), pal.inset_well);
    painter.rect_stroke(
        rect,
        CornerRadius::same(8),
        Stroke::new(0.8_f32, pal.hairline),
        StrokeKind::Inside,
    );

    let inner = rect.shrink(5.0);
    let cell = (inner.width() / w as f32).min(inner.height() / h as f32);
    let grid_rect = Rect::from_center_size(inner.center(), Vec2::new(cell * w as f32, cell * h as f32));

    // Obstacles
    for pt in scenario.build_obstacles() {
        let r = Rect::from_min_size(
            Pos2::new(grid_rect.left() + pt.x as f32 * cell, grid_rect.top() + pt.y as f32 * cell),
            Vec2::splat(cell),
        );
        painter.rect_filled(r, CornerRadius::same(1), pal.obstacle_fill);
    }

    // Mini snake in center
    let cx = w / 2;
    let cy = h / 2;
    for i in 0..3 {
        let r = Rect::from_min_size(
            Pos2::new(
                grid_rect.left() + (cx - i) as f32 * cell,
                grid_rect.top() + cy as f32 * cell,
            ),
            Vec2::splat(cell.max(2.0)),
        );
        painter.rect_filled(r, CornerRadius::same(1), pal.sage);
    }

    // Mini food dot
    let food_pos = Pos2::new(
        grid_rect.left() + (w as f32 * 0.72) * cell,
        grid_rect.top() + (h as f32 * 0.30) * cell,
    );
    painter.circle_filled(food_pos, (cell * 0.55).max(2.0), pal.food);
}

fn lerp_u8(a: u8, b: u8, t: f32) -> u8 {
    let t = t.clamp(0.0, 1.0);
    (a as f32 + (b as f32 - a as f32) * t).round() as u8
}

fn draw_dashed_line(
    painter: &egui::Painter,
    from: Pos2,
    to: Pos2,
    dash: f32,
    gap: f32,
    stroke: Stroke,
) {
    let delta = to - from;
    let dist = delta.length();
    if dist < 1.0 {
        return;
    }
    let dir = delta / dist;
    let mut pos = 0.0;
    while pos < dist {
        let end = (pos + dash).min(dist);
        painter.line_segment([from + dir * pos, from + dir * end], stroke);
        pos += dash + gap;
    }
}
