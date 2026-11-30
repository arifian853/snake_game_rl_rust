use crate::agent::{AgentKind, NeuralNetSnapshot};
use crate::env::{Action, DQN_INPUT_DIM, DQN_INPUT_LABELS};
use crate::trainer::SimulationEngine;
use crate::ui::theme::Palette;
use eframe::egui::{self, Color32, CornerRadius, Pos2, Rect, Stroke, StrokeKind, Vec2};

/// Calm, legible Q-Value Decision Inspector + 1-sentence human explanation.
pub fn draw_q_decision_hud(ui: &mut egui::Ui, sim: &SimulationEngine, pal: &Palette) {
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new("Keputusan Agen")
                .size(13.5)
                .strong()
                .color(pal.ink_primary),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            if let Some(dec) = &sim.last_decision {
                let (text, col) = if dec.was_exploration {
                    ("Eksplorasi", pal.ochre)
                } else {
                    ("Eksploitasi", pal.sage)
                };
                egui::Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 30))
                    .corner_radius(CornerRadius::same(9))
                    .inner_margin(egui::Margin::symmetric(8, 2))
                    .show(ui, |ui| {
                        ui.label(egui::RichText::new(text).size(11.0).strong().color(col));
                    });
            }
        });
    });

    ui.add_space(3.0);
    ui.label(
        egui::RichText::new(sim.plain_explanation())
            .size(11.5)
            .color(pal.ink_secondary),
    );
    ui.add_space(8.0);

    let q_vals = sim
        .last_decision
        .as_ref()
        .map(|d| d.q_values)
        .unwrap_or_else(|| sim.agent.eval_q(&sim.current_obs));
    let chosen_idx = sim
        .last_decision
        .as_ref()
        .map(|d| d.action.as_index())
        .unwrap_or(0);

    let max_abs = q_vals.iter().map(|v| v.abs()).fold(1.0_f64, f64::max);

    for action in Action::ALL {
        let i = action.as_index();
        let val = q_vals[i];
        let is_chosen = i == chosen_idx;
        let norm = (val / max_abs).clamp(-1.0, 1.0) as f32;

        ui.horizontal(|ui| {
            ui.add_sized(
                [52.0, 18.0],
                egui::Label::new(
                    egui::RichText::new(action.label())
                        .size(12.0)
                        .color(if is_chosen { pal.ink_primary } else { pal.ink_secondary })
                        .strong(),
                ),
            );

            let bar_w = (ui.available_width() - 58.0).max(60.0);
            let (rect, _) = ui.allocate_exact_size(Vec2::new(bar_w, 14.0), egui::Sense::hover());
            let painter = ui.painter();

            painter.rect_filled(rect, CornerRadius::same(7), pal.inset_well);

            let mid_x = rect.center().x;
            painter.line_segment(
                [Pos2::new(mid_x, rect.top() + 2.0), Pos2::new(mid_x, rect.bottom() - 2.0)],
                Stroke::new(0.8_f32, pal.hairline),
            );

            let fill_color = if norm >= 0.0 {
                if is_chosen { pal.sage } else { pal.slate_blue }
            } else {
                pal.terracotta
            };

            let half_w = rect.width() * 0.46;
            let bar_rect = if norm >= 0.0 {
                Rect::from_min_max(
                    Pos2::new(mid_x, rect.top() + 2.5),
                    Pos2::new(mid_x + half_w * norm, rect.bottom() - 2.5),
                )
            } else {
                Rect::from_min_max(
                    Pos2::new(mid_x + half_w * norm, rect.top() + 2.5),
                    Pos2::new(mid_x, rect.bottom() - 2.5),
                )
            };
            painter.rect_filled(bar_rect, CornerRadius::same(5), fill_color);

            ui.add_sized(
                [50.0, 18.0],
                egui::Label::new(
                    egui::RichText::new(format!("{:+.2}", val))
                        .size(11.5)
                        .monospace()
                        .color(if val >= 0.0 { pal.ink_primary } else { pal.terracotta }),
                ),
            );
        });
    }
}

/// Live Neural Network Visualizer (16 -> 24 -> 16 -> 3) harmonized to Warm Beige & Dark themes.
pub fn draw_neural_network_panel(ui: &mut egui::Ui, snap: &NeuralNetSnapshot, pal: &Palette) {
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new("Jaringan Saraf (16 → 24 → 16 → 3)")
                .size(13.0)
                .strong()
                .color(pal.ink_primary),
        );
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(
                egui::RichText::new(format!("Loss {:.4}", snap.last_loss))
                    .size(11.0)
                    .monospace()
                    .color(pal.ink_muted),
            );
        });
    });

    ui.add_space(5.0);

    let avail_w = ui.available_width().max(240.0);
    let height = 228.0;
    let (rect, _) = ui.allocate_exact_size(Vec2::new(avail_w, height), egui::Sense::hover());
    let painter = ui.painter_at(rect);

    let canvas_fill = if pal.is_dark {
        pal.inset_well
    } else {
        Color32::from_rgba_unmultiplied(110, 96, 78, 22)
    };
    painter.rect_filled(rect, CornerRadius::same(14), canvas_fill);
    painter.rect_stroke(
        rect,
        CornerRadius::same(14),
        Stroke::new(0.8_f32, pal.hairline),
        StrokeKind::Inside,
    );

    let pad_l = 48.0;
    let pad_r = 66.0;
    let pad_y = 14.0;
    let usable_w = (rect.width() - pad_l - pad_r).max(110.0);
    let usable_h = (rect.height() - pad_y * 2.0).max(80.0);

    let xs = [
        rect.left() + pad_l,
        rect.left() + pad_l + usable_w * 0.34,
        rect.left() + pad_l + usable_w * 0.68,
        rect.left() + pad_l + usable_w,
    ];

    let layer_positions = |count: usize, x: f32| -> Vec<Pos2> {
        let mut pts = Vec::with_capacity(count);
        for i in 0..count {
            let frac = if count <= 1 {
                0.5
            } else {
                i as f32 / (count - 1) as f32
            };
            pts.push(Pos2::new(x, rect.top() + pad_y + frac * usable_h));
        }
        pts
    };

    let p_in = layer_positions(DQN_INPUT_DIM, xs[0]);
    let p_h1 = layer_positions(snap.hidden1.len(), xs[1]);
    let p_h2 = layer_positions(snap.hidden2.len(), xs[2]);
    let p_out = layer_positions(3, xs[3]);

    draw_synapses(&painter, &p_in, &p_h1, &snap.inputs, &snap.w1, 0.22, pal);
    draw_synapses(&painter, &p_h1, &p_h2, &snap.hidden1, &snap.w2, 0.26, pal);
    draw_synapses(&painter, &p_h2, &p_out, &snap.hidden2, &snap.w3, 0.08, pal);

    for (i, &pos) in p_in.iter().enumerate() {
        let v = snap.inputs[i];
        let intensity = v.abs().clamp(0.0, 1.0);
        let base = if v < 0.0 { pal.terracotta } else { pal.slate_blue };
        let alpha = (48.0 + intensity * 207.0) as u8;
        painter.circle_filled(
            pos,
            3.3,
            Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), alpha),
        );
        painter.text(
            pos - Vec2::new(6.0, 0.0),
            egui::Align2::RIGHT_CENTER,
            DQN_INPUT_LABELS[i],
            egui::FontId::proportional(8.5),
            if intensity > 0.25 { pal.ink_primary } else { pal.ink_muted },
        );
    }

    draw_hidden_nodes(&painter, &p_h1, &snap.hidden1, pal.slate_blue, 3.1);
    draw_hidden_nodes(&painter, &p_h2, &snap.hidden2, pal.sage, 3.6);

    let mut best_idx = 0usize;
    if snap.outputs[1] > snap.outputs[best_idx] {
        best_idx = 1;
    }
    if snap.outputs[2] > snap.outputs[best_idx] {
        best_idx = 2;
    }

    let out_icons = ["↑", "→", "←"];
    for (i, &pos) in p_out.iter().enumerate() {
        let q = snap.outputs[i];
        let is_best = i == best_idx;
        let col = if is_best {
            pal.sage
        } else if q >= 0.0 {
            pal.slate_blue
        } else {
            pal.terracotta
        };

        if is_best {
            painter.circle_filled(
                pos,
                10.0,
                Color32::from_rgba_unmultiplied(col.r(), col.g(), col.b(), 44),
            );
        }
        painter.circle_filled(pos, 6.2, col);
        painter.text(
            pos + Vec2::new(10.0, 0.0),
            egui::Align2::LEFT_CENTER,
            format!("{} {:+.1}", out_icons[i], q),
            egui::FontId::monospace(10.0),
            if is_best { pal.ink_primary } else { pal.ink_secondary },
        );
    }

    ui.add_space(6.0);

    let replay_frac = (snap.replay_size as f32 / snap.replay_capacity.max(1) as f32).clamp(0.0, 1.0);
    draw_mini_progress(
        ui,
        "Memori Pengalaman",
        &format!("{} / {}", snap.replay_size, snap.replay_capacity),
        replay_frac,
        pal.slate_blue,
        pal,
    );
    draw_mini_progress(
        ui,
        "Sinkronisasi Target",
        &format!("{:.0}%", snap.target_sync_progress * 100.0),
        snap.target_sync_progress,
        pal.sage,
        pal,
    );
}

fn draw_synapses(
    painter: &egui::Painter,
    src_pos: &[Pos2],
    dst_pos: &[Pos2],
    src_act: &[f32],
    weights: &[f32],
    min_strength: f32,
    pal: &Palette,
) {
    let in_dim = src_pos.len();
    for (o, &dp) in dst_pos.iter().enumerate() {
        let row = o * in_dim;
        for (i, &sp) in src_pos.iter().enumerate() {
            let w = weights[row + i];
            let signal = (w * (0.25 + src_act[i].abs().min(2.2))).abs();
            if signal < min_strength {
                continue;
            }
            let (alpha, width, base) = if pal.is_dark {
                let a = (signal * 110.0).clamp(20.0, 155.0) as u8;
                let bw = (signal * 1.05).clamp(0.5, 1.85);
                let col = if w >= 0.0 { pal.sage } else { pal.terracotta };
                (a, bw, col)
            } else {
                // Deeper, crisper ink-toned sage & terracotta on Warm Beige canvas!
                let a = (signal * 145.0).clamp(38.0, 210.0) as u8;
                let bw = (signal * 1.15).clamp(0.7, 2.0);
                let col = if w >= 0.0 {
                    Color32::from_rgb(36, 102, 76)
                } else {
                    Color32::from_rgb(184, 66, 52)
                };
                (a, bw, col)
            };
            painter.line_segment(
                [sp, dp],
                Stroke::new(width, Color32::from_rgba_unmultiplied(base.r(), base.g(), base.b(), alpha)),
            );
        }
    }
}

fn draw_hidden_nodes(
    painter: &egui::Painter,
    positions: &[Pos2],
    activations: &[f32],
    accent: Color32,
    radius: f32,
) {
    let max_act = activations.iter().map(|a| a.abs()).fold(0.5_f32, f32::max);
    for (i, &pos) in positions.iter().enumerate() {
        let norm = (activations[i] / max_act).clamp(0.0, 1.0);
        let alpha = (38.0 + norm * 215.0) as u8;
        painter.circle_filled(
            pos,
            radius,
            Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), alpha),
        );
    }
}

/// Calm State Bit Indicators + Step-by-Step Bellman Equation for Tabular Q / Double Q.
pub fn draw_tabular_inspector(ui: &mut egui::Ui, sim: &SimulationEngine, pal: &Palette) {
    let is_smart = sim.agent.kind() == AgentKind::DoubleQ;
    ui.horizontal(|ui| {
        ui.label(
            egui::RichText::new(if is_smart {
                "Sensor Keadaan (14-bit)"
            } else {
                "Sensor Keadaan (11-bit)"
            })
            .size(13.0)
            .strong()
            .color(pal.ink_primary),
        );
        if let Some(dec) = &sim.last_decision {
            ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                ui.label(
                    egui::RichText::new(format!("#{}", dec.state_key))
                        .size(10.5)
                        .monospace()
                        .color(pal.ink_muted),
                );
            });
        }
    });

    ui.add_space(5.0);

    let bits = if is_smart {
        sim.current_obs.smart_bits
    } else {
        sim.current_obs.classic_bits
    };

    // Explicit clean rows so pills NEVER wrap vertically character-by-character
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        bit_pill(ui, "Bahaya ↑", (bits & (1 << 0)) != 0, pal.terracotta, pal);
        bit_pill(ui, "Bahaya →", (bits & (1 << 1)) != 0, pal.terracotta, pal);
        bit_pill(ui, "Bahaya ←", (bits & (1 << 2)) != 0, pal.terracotta, pal);
    });
    ui.add_space(4.0);
    ui.horizontal(|ui| {
        ui.spacing_mut().item_spacing.x = 6.0;
        bit_pill(ui, "Makan L", (bits & (1 << 7)) != 0, pal.sage, pal);
        bit_pill(ui, "Makan R", (bits & (1 << 8)) != 0, pal.sage, pal);
        bit_pill(ui, "Makan U", (bits & (1 << 9)) != 0, pal.sage, pal);
        bit_pill(ui, "Makan D", (bits & (1 << 10)) != 0, pal.sage, pal);
    });
    if is_smart {
        ui.add_space(4.0);
        ui.horizontal(|ui| {
            ui.spacing_mut().item_spacing.x = 6.0;
            bit_pill(ui, "Buntu ↑", (bits & (1 << 11)) != 0, pal.ochre, pal);
            bit_pill(ui, "Buntu →", (bits & (1 << 12)) != 0, pal.ochre, pal);
            bit_pill(ui, "Buntu ←", (bits & (1 << 13)) != 0, pal.ochre, pal);
        });
    }

    ui.add_space(10.0);

    egui::Frame::NONE
        .fill(pal.inset_well)
        .stroke(Stroke::new(0.8_f32, pal.hairline))
        .corner_radius(CornerRadius::same(12))
        .inner_margin(egui::Margin::same(10))
        .show(ui, |ui| {
            ui.label(
                egui::RichText::new("Pembaruan Bellman")
                    .size(12.0)
                    .strong()
                    .color(pal.ink_primary),
            );
            ui.label(
                egui::RichText::new("Q_baru = Q_lama + α · (R + γ·max Q' − Q_lama)")
                    .size(10.5)
                    .monospace()
                    .color(pal.ink_muted),
            );
            ui.add_space(4.0);
            if let Some(upd) = &sim.last_update {
                let p = sim.agent.params();
                ui.label(
                    egui::RichText::new(format!(
                        "{:+.3} = {:+.3} + {:.2}·({:+.1} + {:.2}·{:+.2} − {:+.3})",
                        upd.new_q,
                        upd.old_q,
                        p.learning_rate,
                        upd.reward,
                        p.discount_factor,
                        upd.max_next_q,
                        upd.old_q
                    ))
                    .size(11.0)
                    .monospace()
                    .color(pal.ink_primary),
                );
                let td_col = if upd.td_error >= 0.0 { pal.sage } else { pal.terracotta };
                ui.label(
                    egui::RichText::new(format!(
                        "Selisih belajar (δ): {:+.3} · Aksi {}",
                        upd.td_error,
                        upd.action.short_label()
                    ))
                    .size(11.0)
                    .color(td_col),
                );
            } else {
                ui.label(
                    egui::RichText::new("Tekan Step (+1) saat latihan untuk melihat perhitungan Bellman.")
                        .size(11.0)
                        .color(pal.ink_muted),
                );
            }
        });

    ui.add_space(8.0);
    let st = sim.agent.stats();
    let frac = st.states_visited as f32 / st.states_capacity.max(1) as f32;
    draw_mini_progress(
        ui,
        "Keadaan Dipelajari",
        &format!("{} / {} ({:.1}%)", st.states_visited, st.states_capacity, frac * 100.0),
        frac,
        pal.sage,
        pal,
    );
}

fn bit_pill(ui: &mut egui::Ui, label: &str, active: bool, accent: Color32, pal: &Palette) {
    let font = egui::FontId::proportional(10.5);
    let fill = if active {
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 36)
    } else {
        pal.inset_well
    };
    let stroke_col = if active {
        Color32::from_rgba_unmultiplied(accent.r(), accent.g(), accent.b(), 130)
    } else {
        pal.hairline
    };
    let text_col = if active { accent } else { pal.ink_muted };

    let galley = ui.painter().layout_no_wrap(label.to_string(), font, text_col);
    let w = galley.size().x + 14.0;
    let h = 21.0;

    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, h), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(8), fill);
    painter.rect_stroke(
        rect,
        CornerRadius::same(8),
        Stroke::new(0.8_f32, stroke_col),
        StrokeKind::Inside,
    );
    let text_pos = Pos2::new(
        rect.center().x - galley.size().x * 0.5,
        rect.center().y - galley.size().y * 0.5,
    );
    painter.galley(text_pos, galley, text_col);
}

fn draw_mini_progress(
    ui: &mut egui::Ui,
    label: &str,
    right_txt: &str,
    frac: f32,
    accent: Color32,
    pal: &Palette,
) {
    ui.horizontal(|ui| {
        ui.label(egui::RichText::new(label).size(11.0).color(pal.ink_secondary));
        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
            ui.label(egui::RichText::new(right_txt).size(10.5).monospace().color(pal.ink_muted));
        });
    });

    let w = ui.available_width().max(80.0);
    let (rect, _) = ui.allocate_exact_size(Vec2::new(w, 5.5), egui::Sense::hover());
    let painter = ui.painter();
    painter.rect_filled(rect, CornerRadius::same(3), pal.inset_well);
    let fill_w = rect.width() * frac.clamp(0.0, 1.0);
    if fill_w > 1.0 {
        painter.rect_filled(
            Rect::from_min_size(rect.min, Vec2::new(fill_w, rect.height())),
            CornerRadius::same(3),
            accent,
        );
    }
}
