use bytemuck::{Pod, Zeroable};
use eframe::egui;
use eframe::egui_wgpu;
use eframe::wgpu;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Arc;

const MAX_GLASS_PANELS: usize = 64;
const UNIFORM_STRIDE: u64 = 256; // Guaranteed >= min_uniform_buffer_offset_alignment on all GPUs

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct BackdropUniforms {
    time: f32,
    aspect: f32,
    is_dark: f32,
    eat_pulse: f32,
    death_pulse: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct GlassPanelUniforms {
    // [min_x, min_y, width, height] in logical screen points
    rect: [f32; 4],
    // [screen_w, screen_h, radius, is_dark]
    screen_radius_dark: [f32; 4],
    // [time, tint_alpha, pixels_per_point, shadow_strength]
    params: [f32; 4],
}

/// Shared procedural warm editorial light-field used by both the full-window backdrop
/// and every refracting Liquid Glass capsule/sheet so refraction & blur match seamlessly!
const SHARED_AMBIENT_WGSL: &str = r#"
fn orb(p: vec2<f32>, center: vec2<f32>, radius: f32) -> f32 {
    let d = length(p - center);
    return exp(-(d * d) / (radius * radius));
}

fn sample_ambient(uv: vec2<f32>, aspect: f32, time: f32, is_dark: f32) -> vec3<f32> {
    let t = time * 0.14;
    let p = vec2<f32>((uv.x - 0.5) * aspect, uv.y - 0.5);

    let c1 = vec2<f32>(sin(t * 0.75) * 0.42 * aspect * 0.5, cos(t * 0.62) * 0.28 - 0.10);
    let c2 = vec2<f32>(cos(t * 0.52 + 1.9) * 0.40 * aspect * 0.5, sin(t * 0.68 + 0.8) * 0.28 + 0.12);
    let c3 = vec2<f32>(sin(t * 0.44 + 3.5) * 0.36 * aspect * 0.5, cos(t * 0.50 + 2.2) * 0.24);

    let o1 = orb(p, c1, 0.52);
    let o2 = orb(p, c2, 0.56);
    let o3 = orb(p, c3, 0.46);

    // Subtle organic liquid wave for gentle glass refraction cues
    let wave = sin(p.x * 3.1 + t * 1.1 + sin(p.y * 2.9 - t * 0.8)) * 0.5 + 0.5;
    let caustic = smoothstep(0.55, 1.0, wave);

    // Warm Beige Editorial Light Theme (#F4EFE6 base, soft sand / sage / terracotta blooms)
    var light_col = mix(
        vec3<f32>(0.962, 0.942, 0.908),
        vec3<f32>(0.922, 0.892, 0.845),
        smoothstep(0.0, 1.0, uv.y)
    );
    light_col = mix(light_col, vec3<f32>(0.858, 0.892, 0.856), o1 * 0.42); // Soft sage mist
    light_col = mix(light_col, vec3<f32>(0.935, 0.856, 0.818), o2 * 0.44); // Soft dusty rosewood
    light_col = mix(light_col, vec3<f32>(0.968, 0.930, 0.858), o3 * 0.36); // Warm sunlight cream
    light_col += vec3<f32>(0.025, 0.020, 0.012) * caustic;

    // Calm Warm Espresso-Charcoal Dark Theme (#171614 base, subtle warm taupe / sage / slate blooms)
    var dark_col = mix(
        vec3<f32>(0.098, 0.094, 0.088),
        vec3<f32>(0.068, 0.066, 0.062),
        smoothstep(0.0, 1.0, uv.y)
    );
    dark_col += vec3<f32>(0.055, 0.110, 0.088) * o1 * 0.55; // Deep muted sage
    dark_col += vec3<f32>(0.125, 0.082, 0.062) * o2 * 0.48; // Warm bronze-terracotta
    dark_col += vec3<f32>(0.068, 0.088, 0.118) * o3 * 0.45; // Muted slate mist
    dark_col += vec3<f32>(0.024, 0.022, 0.018) * caustic;

    return mix(light_col, dark_col, clamp(is_dark, 0.0, 1.0));
}
"#;

const BACKDROP_WGSL: &str = r#"
struct Uniforms {
    time: f32,
    aspect: f32,
    is_dark: f32,
    eat_pulse: f32,
    death_pulse: f32,
    _pad0: f32,
    _pad1: f32,
    _pad2: f32,
};

@group(0) @binding(0)
var<uniform> u: Uniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -3.0),
        vec2<f32>(-1.0,  1.0),
        vec2<f32>( 3.0,  1.0)
    );
    let p = positions[vi];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    var col = sample_ambient(in.uv, u.aspect, u.time, u.is_dark);

    let p = vec2<f32>((in.uv.x - 0.5) * u.aspect, in.uv.y - 0.5);
    let edge = smoothstep(0.32, 0.95, length(p));

    // Whisper-soft reactive feedback on eat / collision
    let eat_tint = mix(vec3<f32>(0.24, 0.52, 0.40), vec3<f32>(0.22, 0.58, 0.44), u.is_dark);
    let death_tint = mix(vec3<f32>(0.76, 0.36, 0.28), vec3<f32>(0.72, 0.28, 0.24), u.is_dark);
    col = mix(col, eat_tint, u.eat_pulse * 0.06 * edge);
    col = mix(col, death_tint, u.death_pulse * 0.07 * edge);

    return vec4<f32>(col, 1.0);
}
"#;

const GLASS_PANEL_WGSL: &str = r#"
struct PanelUniforms {
    rect: vec4<f32>,               // min_x, min_y, width, height (in logical points)
    screen_radius_dark: vec4<f32>, // screen_w, screen_h, radius, is_dark
    params: vec4<f32>,             // time, tint_alpha, highlight_boost, shadow_strength
};

@group(0) @binding(0)
var<uniform> u: PanelUniforms;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) local_uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> VsOut {
    // Full-quad covering the callback viewport (which includes shadow margin)
    var pts = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 1.0,  1.0),
        vec2<f32>(-1.0,  1.0)
    );
    let p = pts[vi];
    var out: VsOut;
    out.pos = vec4<f32>(p, 0.0, 1.0);
    out.local_uv = vec2<f32>(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
    return out;
}

// Continuous rounded-box SDF (smooth Apple capsule / squircle feel)
fn sd_rounded_box(p: vec2<f32>, b: vec2<f32>, r: f32) -> f32 {
    let q = abs(p) - b + vec2<f32>(r, r);
    return length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - r;
}

fn sample_blurred(uv: vec2<f32>, aspect: f32, time: f32, is_dark: f32, spread: f32) -> vec3<f32> {
    var acc = sample_ambient(uv, aspect, time, is_dark) * 0.24;
    let o1 = vec2<f32>(spread, 0.0);
    let o2 = vec2<f32>(0.0, spread);
    let d1 = vec2<f32>(spread * 0.72, spread * 0.72);
    let d2 = vec2<f32>(spread * 0.72, -spread * 0.72);

    acc += sample_ambient(uv + o1, aspect, time, is_dark) * 0.11;
    acc += sample_ambient(uv - o1, aspect, time, is_dark) * 0.11;
    acc += sample_ambient(uv + o2, aspect, time, is_dark) * 0.11;
    acc += sample_ambient(uv - o2, aspect, time, is_dark) * 0.11;
    acc += sample_ambient(uv + d1, aspect, time, is_dark) * 0.08;
    acc += sample_ambient(uv - d1, aspect, time, is_dark) * 0.08;
    acc += sample_ambient(uv + d2, aspect, time, is_dark) * 0.08;
    acc += sample_ambient(uv - d2, aspect, time, is_dark) * 0.08;
    return acc;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let ppp = max(u.params.z, 0.5);
    let screen_px = in.pos.xy / ppp;
    let panel_size = u.rect.zw;
    let half_ext = panel_size * 0.5;
    let panel_center = u.rect.xy + half_ext;
    let rel = screen_px - panel_center;
    let radius = min(u.screen_radius_dark.z, min(half_ext.x, half_ext.y));

    let d = sd_rounded_box(rel, half_ext, radius);

    let screen_size = max(u.screen_radius_dark.xy, vec2<f32>(1.0));
    let uv = screen_px / screen_size;
    let aspect = screen_size.x / screen_size.y;
    let is_dark = u.screen_radius_dark.w;
    let time = u.params.x;

    // 1. Soft exterior elevation shadow (only outside SDF)
    if d > 1.0 {
        let shadow_rel = rel - vec2<f32>(0.0, 5.0);
        let ds = sd_rounded_box(shadow_rel, half_ext, radius);
        let shadow_falloff = exp(-max(ds, 0.0) * 0.19) * u.params.w;
        let shadow_col = mix(vec3<f32>(0.24, 0.19, 0.14), vec3<f32>(0.0, 0.0, 0.0), is_dark);
        let shadow_alpha = shadow_falloff * mix(0.14, 0.36, is_dark);
        return vec4<f32>(shadow_col, shadow_alpha);
    }

    // 2. SDF Surface Normal for real Apple Liquid Glass rim lensing & refraction
    let eps = 1.25;
    let gx = sd_rounded_box(rel + vec2<f32>(eps, 0.0), half_ext, radius)
           - sd_rounded_box(rel - vec2<f32>(eps, 0.0), half_ext, radius);
    let gy = sd_rounded_box(rel + vec2<f32>(0.0, eps), half_ext, radius)
           - sd_rounded_box(rel - vec2<f32>(0.0, eps), half_ext, radius);
    let grad_len = max(length(vec2<f32>(gx, gy)), 0.0001);
    let n2 = vec2<f32>(gx, gy) / grad_len;

    // Physical lens shoulder profile: flat center, high curvature within 14px of rim
    let rim_width = 14.0;
    let rim_t = clamp(1.0 - (-d) / rim_width, 0.0, 1.0);
    let lens_bend = rim_t * rim_t * rim_t;
    let refract_offset = -n2 * lens_bend * 0.032;

    // Subtle chromatic dispersion along the high-curvature glass rim
    let disp = n2 * lens_bend * 0.0045;
    let blur_spread = mix(0.022, 0.009, lens_bend);

    let refr_r = sample_blurred(uv + refract_offset + disp, aspect, time, is_dark, blur_spread).r;
    let refr_g = sample_blurred(uv + refract_offset,        aspect, time, is_dark, blur_spread).g;
    let refr_b = sample_blurred(uv + refract_offset - disp, aspect, time, is_dark, blur_spread).b;
    var glass_col = vec3<f32>(refr_r, refr_g, refr_b);

    // 3. Adaptive Warm Liquid Glass Material Tint (Regular vs Subtle)
    let light_tint = vec3<f32>(0.996, 0.986, 0.968); // Luminous warm porcelain cream
    let dark_tint  = vec3<f32>(0.155, 0.148, 0.138); // Calm smoked espresso glass
    let mat_tint = mix(light_tint, dark_tint, is_dark);
    let tint_mix = u.params.y;
    glass_col = mix(glass_col, mat_tint, tint_mix);

    // Subtle internal luminous depth gradient (brighter toward top edge like overhead softbox)
    let vertical_t = clamp((rel.y + half_ext.y) / max(panel_size.y, 1.0), 0.0, 1.0);
    let top_glow = (1.0 - vertical_t) * mix(0.055, 0.040, is_dark);
    glass_col += vec3<f32>(1.0, 0.985, 0.96) * top_glow;

    // 4. Directional Fresnel Specular Rim Highlight (signature Apple Liquid Glass edge)
    let light_dir = normalize(vec2<f32>(-0.55, -0.83));
    let spec_align = max(dot(n2, light_dir), 0.0);
    let bounce_align = max(dot(n2, -light_dir), 0.0);

    let thin_rim = smoothstep(-2.4, -0.2, d);
    let soft_shoulder = smoothstep(-7.5, -0.4, d) * (1.0 - smoothstep(-1.2, 0.2, d));

    let spec_strength = 0.35 + 0.65 * pow(spec_align, 1.8);
    let spec_col = mix(vec3<f32>(1.0, 0.995, 0.985), vec3<f32>(0.96, 0.94, 0.90), is_dark);
    glass_col += spec_col * thin_rim * spec_strength * mix(0.62, 0.34, is_dark);
    glass_col += spec_col * soft_shoulder * pow(spec_align, 2.2) * mix(0.24, 0.12, is_dark);
    glass_col += spec_col * thin_rim * pow(bounce_align, 2.0) * mix(0.20, 0.11, is_dark);

    // Delicate hairline framing edge for crisp contrast on warm beige
    let hairline = smoothstep(-1.25, 0.0, d);
    let border_col = mix(vec3<f32>(0.34, 0.28, 0.22), vec3<f32>(0.94, 0.90, 0.85), is_dark);
    glass_col = mix(glass_col, border_col, hairline * mix(0.11, 0.14, is_dark));

    // Smooth anti-aliased alpha transition at boundary
    let edge_aa = 1.0 - smoothstep(-0.75, 0.75, d);
    return vec4<f32>(glass_col, edge_aa * mix(0.92, 0.90, is_dark));
}
"#;

struct LiquidGlassResources {
    backdrop_pipeline: wgpu::RenderPipeline,
    backdrop_bind_group: wgpu::BindGroup,
    backdrop_uniform: wgpu::Buffer,

    panel_pipeline: wgpu::RenderPipeline,
    panel_bind_group: wgpu::BindGroup,
    panel_uniform: wgpu::Buffer,
    next_slot: usize,
}

pub fn init_backdrop_resources(cc: &eframe::CreationContext<'_>) {
    let Some(render_state) = cc.wgpu_render_state.as_ref() else {
        return;
    };
    let device = &render_state.device;

    // 1. Backdrop pipeline
    let backdrop_src = format!("{SHARED_AMBIENT_WGSL}\n{BACKDROP_WGSL}");
    let backdrop_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("liquid_backdrop_shader"),
        source: wgpu::ShaderSource::Wgsl(backdrop_src.into()),
    });

    let backdrop_uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("liquid_backdrop_uniform"),
        size: std::mem::size_of::<BackdropUniforms>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let backdrop_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("liquid_backdrop_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    });

    let backdrop_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("liquid_backdrop_bg"),
        layout: &backdrop_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: backdrop_uniform.as_entire_binding(),
        }],
    });

    let backdrop_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("liquid_backdrop_pl"),
        bind_group_layouts: &[&backdrop_bgl],
        push_constant_ranges: &[],
    });

    let backdrop_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("liquid_backdrop_pipeline"),
        layout: Some(&backdrop_pl),
        vertex: wgpu::VertexState {
            module: &backdrop_shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &backdrop_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(render_state.target_format.into())],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    // 2. Refracting SDF Liquid Glass Panel pipeline (dynamic uniform buffer for up to 64 panels/frame)
    let panel_src = format!("{SHARED_AMBIENT_WGSL}\n{GLASS_PANEL_WGSL}");
    let panel_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("liquid_glass_panel_shader"),
        source: wgpu::ShaderSource::Wgsl(panel_src.into()),
    });

    let panel_uniform = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("liquid_glass_panel_uniforms"),
        size: UNIFORM_STRIDE * MAX_GLASS_PANELS as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });

    let panel_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("liquid_glass_panel_bgl"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: true,
                min_binding_size: wgpu::BufferSize::new(
                    std::mem::size_of::<GlassPanelUniforms>() as u64,
                ),
            },
            count: None,
        }],
    });

    let panel_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("liquid_glass_panel_bg"),
        layout: &panel_bgl,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                buffer: &panel_uniform,
                offset: 0,
                size: wgpu::BufferSize::new(std::mem::size_of::<GlassPanelUniforms>() as u64),
            }),
        }],
    });

    let panel_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: Some("liquid_glass_panel_pl"),
        bind_group_layouts: &[&panel_bgl],
        push_constant_ranges: &[],
    });

    let panel_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("liquid_glass_panel_pipeline"),
        layout: Some(&panel_pl),
        vertex: wgpu::VertexState {
            module: &panel_shader,
            entry_point: Some("vs_main"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &panel_shader,
            entry_point: Some("fs_main"),
            targets: &[Some(wgpu::ColorTargetState {
                format: render_state.target_format,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })],
            compilation_options: Default::default(),
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: None,
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    });

    render_state
        .renderer
        .write()
        .callback_resources
        .insert(LiquidGlassResources {
            backdrop_pipeline,
            backdrop_bind_group,
            backdrop_uniform,
            panel_pipeline,
            panel_bind_group,
            panel_uniform,
            next_slot: 0,
        });
}

struct BackdropCallback {
    uniforms: BackdropUniforms,
}

impl egui_wgpu::CallbackTrait for BackdropCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(res) = callback_resources.get_mut::<LiquidGlassResources>() {
            res.next_slot = 0;
            queue.write_buffer(&res.backdrop_uniform, 0, bytemuck::bytes_of(&self.uniforms));
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(res) = callback_resources.get::<LiquidGlassResources>() {
            render_pass.set_pipeline(&res.backdrop_pipeline);
            render_pass.set_bind_group(0, &res.backdrop_bind_group, &[]);
            render_pass.draw(0..3, 0..1);
        }
    }
}

struct GlassPanelCallback {
    uniforms: GlassPanelUniforms,
    slot: Arc<AtomicU32>,
}

impl egui_wgpu::CallbackTrait for GlassPanelCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(res) = callback_resources.get_mut::<LiquidGlassResources>() {
            let idx = res.next_slot.min(MAX_GLASS_PANELS - 1);
            res.next_slot = (res.next_slot + 1).min(MAX_GLASS_PANELS - 1);
            self.slot.store(idx as u32, Ordering::Relaxed);
            let mut u = self.uniforms;
            u.params[2] = screen_descriptor.pixels_per_point;
            let offset = (idx as u64) * UNIFORM_STRIDE;
            queue.write_buffer(&res.panel_uniform, offset, bytemuck::bytes_of(&u));
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(res) = callback_resources.get::<LiquidGlassResources>() {
            let idx = self.slot.load(Ordering::Relaxed);
            let dyn_offset = idx * (UNIFORM_STRIDE as u32);
            render_pass.set_pipeline(&res.panel_pipeline);
            render_pass.set_bind_group(0, &res.panel_bind_group, &[dyn_offset]);
            render_pass.draw(0..6, 0..1);
        }
    }
}

pub fn paint_liquid_backdrop(
    painter: &egui::Painter,
    rect: egui::Rect,
    time: f32,
    is_dark: bool,
    eat_pulse: f32,
    death_pulse: f32,
) {
    let aspect = (rect.width() / rect.height().max(1.0)).max(0.5);
    let cb = egui_wgpu::Callback::new_paint_callback(
        rect,
        BackdropCallback {
            uniforms: BackdropUniforms {
                time,
                aspect,
                is_dark: if is_dark { 1.0 } else { 0.0 },
                eat_pulse,
                death_pulse,
                _pad0: 0.0,
                _pad1: 0.0,
                _pad2: 0.0,
            },
        },
    );
    painter.add(cb);
}

/// Builds a `Shape::Callback` that paints a physical GPU-refracting Liquid Glass capsule/sheet at `rect`.
pub fn build_liquid_glass_shape(
    rect: egui::Rect,
    screen_rect: egui::Rect,
    radius: f32,
    time: f32,
    is_dark: bool,
    tint_alpha: f32,
    shadow_strength: f32,
) -> egui::Shape {
    let shadow_pad = 16.0;
    let draw_rect = rect.expand(shadow_pad);
    let cb = egui_wgpu::Callback::new_paint_callback(
        draw_rect,
        GlassPanelCallback {
            uniforms: GlassPanelUniforms {
                rect: [rect.min.x, rect.min.y, rect.width(), rect.height()],
                screen_radius_dark: [
                    screen_rect.width(),
                    screen_rect.height(),
                    radius,
                    if is_dark { 1.0 } else { 0.0 },
                ],
                params: [time, tint_alpha, 1.0, shadow_strength],
            },
            slot: Arc::new(AtomicU32::new(0)),
        },
    );
    egui::Shape::Callback(cb)
}
