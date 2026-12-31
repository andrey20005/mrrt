use glam::{Mat3, Vec2, Vec3};
use winit::dpi::PhysicalSize;
use winit::event::WindowEvent;
use wgpu::util::DeviceExt;
use winit::keyboard::{KeyCode, PhysicalKey};
use crate::app_prelude::{AppLogic, AppState};
use crate::camera::Camera;
use crate::fps_counter::FrameTimeCounter;
use crate::polygon::{Polygon, PolygonSliceExt};
use crate::bvh::{self, BvhNode};
use crate::obj_parser;
use crate::shaders::{path_splitter, lighting, compositor, denoise_pass1, denoise_pass2, denoise_pass3, primary_raster};
use crate::texture_mapping::{RenderTexture, TextureMapping};

// G-buffer для первого попадания камерного луча, заполняется растеризацией.
struct GBuffer {
    // Сами текстуры не читаются в коде, но держат ресурсы живыми.
    _position_texture: wgpu::Texture,
    position_view: wgpu::TextureView,
    _poly_texture: wgpu::Texture,
    poly_view: wgpu::TextureView,
    _depth_texture: wgpu::Texture,
    depth_view: wgpu::TextureView,
}

impl GBuffer {
    fn new(device: &wgpu::Device, width: u32, height: u32) -> Self {
        let size = wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };

        let position_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("G-Buffer Position"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            // f32, чтобы точка попадания и расстояние не теряли точность:
            // иначе вторичный луч может снова попасть в ту же поверхность.
            format: wgpu::TextureFormat::Rgba32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        let poly_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("G-Buffer Polygon"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Uint,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        let depth_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("G-Buffer Depth"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });

        let position_view = position_texture.create_view(&Default::default());
        let poly_view = poly_texture.create_view(&Default::default());
        let depth_view = depth_texture.create_view(&Default::default());

        Self {
            _position_texture: position_texture,
            position_view,
            _poly_texture: poly_texture,
            poly_view,
            _depth_texture: depth_texture,
            depth_view,
        }
    }
}

pub struct RayApp {
    // Наши вспомогательные инструменты
    render_texture: RenderTexture,
    texture_mapping: TextureMapping,
    
    // Растеризация первого попадания камерного луча
    primary_raster_pipeline: wgpu::RenderPipeline,
    primary_vertex_buffer: wgpu::Buffer,
    primary_vertex_count: u32,
    gbuffer: GBuffer,

    // Вычислительные пайплайны: трассировка, простой композитинг и денойзер из трёх этапов
    path_splitter_pipeline: wgpu::ComputePipeline,
    lighting_pipeline: wgpu::ComputePipeline,
    compositor_pipeline: wgpu::ComputePipeline,
    denoise_pass1_pipeline: wgpu::ComputePipeline,
    denoise_pass2_pipeline: wgpu::ComputePipeline,
    denoise_pass3_pipeline: wgpu::ComputePipeline,
    denoise_enabled: bool,
    // Доля пикселей, для которых считается освещение: 0.1..1.0.
    lighting_percent: f32,
    
    // Бинд-группы для каждого прохода
    bind_group_primary_raster: primary_raster::bind_groups::BindGroup0,
    bind_group_path_splitter: path_splitter::bind_groups::BindGroup0,
    bind_group_lighting: lighting::bind_groups::BindGroup0,
    bind_group_compositor: compositor::bind_groups::BindGroup0,
    bind_group_denoise_pass1: denoise_pass1::bind_groups::BindGroup0,
    bind_group_denoise_pass2: denoise_pass2::bind_groups::BindGroup0,
    bind_group_denoise_pass3: denoise_pass3::bind_groups::BindGroup0,

    // Промежуточные HDR-текстуры между этапами денойзера:
    // Pass 1 -> tex_a -> Pass 2 -> tex_b -> Pass 3 -> output_texture.
    denoise_tex_a: wgpu::Texture,
    denoise_tex_a_view: wgpu::TextureView,
    denoise_tex_b: wgpu::Texture,
    denoise_tex_b_view: wgpu::TextureView,
    
    // Буферы с данными сцены и промежуточными результатами трассировки
    uniform_buffer:   wgpu::Buffer,
    polygons_buffer:  wgpu::Buffer,
    bvh_buffer:       wgpu::Buffer,
    // Раздельные полутоновые буферы для денойзера:
    // направление и длина пути (8 байт), цвет/нормаль (16 байт), свет (8 байт) на пиксель.
    dir_buffer:       wgpu::Buffer,
    center_buffer:    wgpu::Buffer,
    light_buffer:     wgpu::Buffer,
    spec_buffer:      wgpu::Buffer,
    // Данные для второго шейдера освещения: начало вторичного луча и оставшиеся отскоки.
    surface_buffer:   wgpu::Buffer,
    
    camera: Camera,
    
    // полезные данные
    start_time:     std::time::Instant,
    aspect:         glam::Vec2,
    pixel_size:     f32,
    
    // для анализа частоты кадров
    fps_counter:        FrameTimeCounter,
    last_frame_instant: std::time::Instant,
    time_accumulator:   f32,
}

impl RayApp {
    fn set_lighting_percent(&mut self, percent: f32) {
        self.lighting_percent = percent;
        println!("💡 Рендер освещения: {}%", (percent * 100.0).round() as u32);
    }
}

impl AppLogic for RayApp {
    fn new(state: &AppState) -> Self {
        // --- ЗАГРУЗКА МОДЕЛЕЙ СЦЕНЫ ---
        // Каждая модель: (файл, цвет/яркость, тип материала, сдвиг, поворот).
        // Материал t: -1..1 — смесь зеркала и диффуза, 2 — источник света.
        let mut scene_polygons = Vec::new();
        let models_config = [
            ("cornell_box_walls_and_floor.obj",  Vec3::new(0.8, 0.8, 0.8),      -1.0, Vec3::ZERO, Mat3::IDENTITY),
            ("cornell_box_red_wall.obj",         Vec3::new(0.99, 0.05, 0.05),   -1.0, Vec3::ZERO, Mat3::IDENTITY),
            ("cornell_box_green_wall.obj",       Vec3::new(0.05, 0.99, 0.05),   -1.0, Vec3::ZERO, Mat3::IDENTITY),
            ("cornell_box_blue_wall.obj",        Vec3::new(0.05, 0.05, 0.99),   -1.0, Vec3::ZERO, Mat3::IDENTITY),
            ("cornell_box_lamp.obj",             Vec3::new(1.0, 1.0, 1.0) * 5., -2.0, Vec3::ZERO, Mat3::from_diagonal(Vec3::new(2., 1., 2.))),
            ("suzanne.obj", Vec3::new(0.9, 0.9, 0.9), 1.0, Vec3::new(0.35, 0.001, 0.51), Mat3::IDENTITY),
            ("dragon.obj",  Vec3::new(0.95, 0.85, 0.2), 0.4, Vec3::new(-0.11, 0.001, -0.42), Mat3::from_rotation_y(-40.0_f32.to_radians())),
            ("sphere.obj", Vec3::new(0.9, 0.7, 0.8), 0.0, Vec3::new(-0.43, 0.001, -0.04), Mat3::IDENTITY),
        ];
        
        for (file_name, color, mat_type, translation, rotation) in models_config {
            let path = format!("assets/models/{}", file_name);
            if let Ok(file_data) = std::fs::read_to_string(&path) {
                if let Ok(r) = obj_parser::parse_obj_into_vector(&file_data, color, mat_type, &mut scene_polygons) {
                    if !r.is_empty() {
                        let model_slice = &mut scene_polygons[r];
                        // Сначала вращаем модель, затем переносим,
                        // и в конце отражаем Z, чтобы согласовать систему координат с камерой.
                        model_slice.transform(rotation);
                        model_slice.translate(translation);
                        model_slice.transform(Mat3::from_diagonal(Vec3::new(1., 1., -1.)));
                    }
                } else { log::error!("Ошибка: Не удалось распарсить файл {}", file_name); }
            } else { log::warn!("Предупреждение: Не удалось прочитать файл {}", path); }
        }
        
        // Если ни одну модель загрузить не удалось, добавляем один треугольник-заглушку
        if scene_polygons.is_empty() {
            scene_polygons.push(Polygon::new(
                Vec3::new(-1.0, -1.0, -1.0), Vec3::new( 1.0, -1.0, -1.0),
                Vec3::new( 0.0,  1.0, -1.0), Vec3::new(1.0, 0.5, 0.0), 1.0,
            ));
        }
        
        let polygons_count = scene_polygons.len();
        // Строим BVH на CPU (binned SAH), затем упакуем дерево в один storage-буфер.
        let bvh_start_time = std::time::Instant::now();
        let bvh_tree = BvhNode::new_bvh::<bvh::binned_sah_split::BinnedSahSplit>(&mut scene_polygons, 30, 4);
        let bvh_duration = bvh_start_time.elapsed();
        let bvh_stats = bvh_tree.collect_stats();
        println!("==================================================");
        println!(" СТАТИСТИКА ГЕОМЕТРИЧЕСКОГО ЯДРА ДВИЖКА ");
        println!("==================================================");
        println!("Успешно загружено полигонов: {}", polygons_count);
        println!("Время построения BVH-дерева: {:?}", bvh_duration);
        println!("--------------------------------------------------");
        println!("Всего листьев в дереве:      {}", bvh_stats.total_leaves);
        println!("Глубина дерева (слои):      Мин: {}, Макс: {}, Средняя: {:.2}", bvh_stats.min_depth, bvh_stats.max_depth, bvh_stats.avg_depth);
        println!("Полигонов в одном листе:    Мин: {}, Макс: {}, Среднее: {:.2}", bvh_stats.min_poly_in_leaf, bvh_stats.max_poly_in_leaf, bvh_stats.avg_poly_in_leaf);
        println!("==================================================");

        // Вершины для растеризации первого попадания: по три вершины на полигон.
        let primary_vertices: Vec<[f32; 3]> = scene_polygons.iter().flat_map(|p| {
            [p.v1.to_array(), p.v2.to_array(), p.v3.to_array()]
        }).collect();
        let primary_vertex_count = primary_vertices.len() as u32;
        let primary_vertex_buffer = state.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Primary Vertex Buffer"),
            contents: bytemuck::cast_slice(&primary_vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });

        // Конвертируем CPU-полигоны в GPU-структуры шейдера path_splitter
        let gpu_polygons: Vec<path_splitter::Polygon> = scene_polygons.iter().map(|p| {
            let src = p.to_gpu();
            path_splitter::Polygon {
                global_to_local: src.global_to_local,
                normal: src.normal,
                origin: src.origin,
                color: src.color,
                t: src.t,
            }
        }).collect();

        // Конвертируем BVH в GPU-структуры шейдера path_splitter
        let gpu_bvh_nodes: Vec<path_splitter::BvhNode> = bvh_tree.to_gpu().into_iter().map(|src| {
            path_splitter::BvhNode {
                box_max: src.box_max,
                sec_child_or_first_poly: src.sec_child_or_first_poly,
                box_min: src.box_min,
                poly_count: src.poly_count,
            }
        }).collect();

        // --- УПАКОВКА ДАННЫХ СЦЕНЫ В ENCASE STORAGE-БУФЕРЫ ---
        let mut polygons_encase = encase::StorageBuffer::new(Vec::new());
        polygons_encase.write(&gpu_polygons).unwrap();
        let polygons_buffer = state.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Polygons Storage Buffer"),
            contents: &polygons_encase.into_inner(),
            usage: wgpu::BufferUsages::STORAGE,
        });
        
        let mut bvh_encase = encase::StorageBuffer::new(Vec::new());
        bvh_encase.write(&gpu_bvh_nodes).unwrap();
        let bvh_buffer = state.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("BVH Storage Buffer"),
            contents: &bvh_encase.into_inner(),
            usage: wgpu::BufferUsages::STORAGE,
        });
        
        let uniform_size = <path_splitter::Uniform as encase::ShaderType>::min_size();
        let uniform_buffer = state.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Raytracing Uniform Buffer"),
            size: uniform_size.get(),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- ПРОМЕЖУТОЧНЫЕ БУФЕРЫ ДЛЯ ПЕРВОГО ПРОХОДА (ДЕНОЙЗЕР) ---
        // Текстура рендера в половине разрешения окна для производительности.
        let render_texture = RenderTexture::new(state, 1.0);
        let (v_width, v_height) = render_texture.virtual_size();
        let pixel_count = (v_width * v_height) as u64;
        
        // Направление + длина пути: 8 байт на пиксель.
        let dir_buffer = state.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Dir Buffer"),
            size: pixel_count * 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // Нормаль, материал и цвет точки: 16 байт на пиксель.
        let center_buffer = state.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Center Buffer"),
            size: pixel_count * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // Отражённый свет и флаг шума: 8 байт на пиксель.
        let light_buffer = state.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Light Buffer"),
            size: pixel_count * 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // Направление зеркального отражения: 8 байт на пиксель.
        let spec_buffer = state.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Spec Buffer"),
            size: pixel_count * 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // Данные для второго шейдера освещения: 16 байт на пиксель.
        let surface_buffer = state.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Surface Buffer"),
            size: pixel_count * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // Две промежуточные rgba16float-текстуры между тремя проходами денойзера.
        let denoise_tex_a = state.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Denoise Tex A"),
            size: wgpu::Extent3d {
                width: v_width,
                height: v_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let denoise_tex_a_view = denoise_tex_a.create_view(&Default::default());

        let denoise_tex_b = state.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Denoise Tex B"),
            size: wgpu::Extent3d {
                width: v_width,
                height: v_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let denoise_tex_b_view = denoise_tex_b.create_view(&Default::default());

        let gbuffer = GBuffer::new(&state.device, v_width, v_height);

        // --- СБОРКА ПАЙПЛАЙНОВ ---
        let texture_mapping = TextureMapping::new(state);

        let primary_raster_module = primary_raster::create_shader_module(&state.device);
        let primary_raster_pipeline = state.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Primary Raster Pipeline"),
            layout: Some(&primary_raster::create_pipeline_layout(&state.device)),
            vertex: wgpu::VertexState {
                module: &primary_raster_module,
                entry_point: Some(primary_raster::ENTRY_VERTEX_MAIN),
                buffers: &[Some(wgpu::VertexBufferLayout {
                    array_stride: 12,
                    step_mode: wgpu::VertexStepMode::Vertex,
                    attributes: &[wgpu::VertexAttribute {
                        format: wgpu::VertexFormat::Float32x3,
                        offset: 0,
                        shader_location: 0,
                    }],
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &primary_raster_module,
                entry_point: Some(primary_raster::ENTRY_FRAGMENT_MAIN),
                targets: &[
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::Rgba32Float,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                    Some(wgpu::ColorTargetState {
                        format: wgpu::TextureFormat::R32Uint,
                        blend: None,
                        write_mask: wgpu::ColorWrites::ALL,
                    }),
                ],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let path_splitter_pipeline = state.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Path Splitter Pipeline"),
            layout: Some(&path_splitter::create_pipeline_layout(&state.device)),
            module: &path_splitter::create_shader_module(&state.device),
            entry_point: Some(path_splitter::ENTRY_MAIN_PASS1),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let lighting_pipeline = state.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Lighting Pipeline"),
            layout: Some(&lighting::create_pipeline_layout(&state.device)),
            module: &lighting::create_shader_module(&state.device),
            entry_point: Some(lighting::ENTRY_MAIN_LIGHTING),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        
        let compositor_layout = compositor::create_pipeline_layout(&state.device);
        let compositor_module = compositor::create_shader_module(&state.device);
        let compositor_pipeline = state.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Compositor Pipeline"),
            layout: Some(&compositor_layout),
            module: &compositor_module,
            // main_pass2 — простая сборка кадра без денойзера
            entry_point: Some(compositor::ENTRY_MAIN_PASS2),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let denoise_pass1_pipeline = state.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Denoise Pass 1 Pipeline"),
            layout: Some(&denoise_pass1::create_pipeline_layout(&state.device)),
            module: &denoise_pass1::create_shader_module(&state.device),
            entry_point: Some(denoise_pass1::ENTRY_MAIN_DENOISE_PASS1),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let denoise_pass2_pipeline = state.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Denoise Pass 2 Pipeline"),
            layout: Some(&denoise_pass2::create_pipeline_layout(&state.device)),
            module: &denoise_pass2::create_shader_module(&state.device),
            entry_point: Some(denoise_pass2::ENTRY_MAIN_DENOISE_PASS2),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        let denoise_pass3_pipeline = state.device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("Denoise Pass 3 Pipeline"),
            layout: Some(&denoise_pass3::create_pipeline_layout(&state.device)),
            module: &denoise_pass3::create_shader_module(&state.device),
            entry_point: Some(denoise_pass3::ENTRY_MAIN_DENOISE_PASS3),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });

        let bindings_raster = primary_raster::bind_groups::BindGroupLayout0 {
            uf: uniform_buffer.as_entire_buffer_binding(),
            polygons: polygons_buffer.as_entire_buffer_binding(),
        };
        let bind_group_primary_raster = primary_raster::bind_groups::BindGroup0::from_bindings(&state.device, bindings_raster);

        let bindings1 = path_splitter::bind_groups::BindGroupLayout0 {
            uf: uniform_buffer.as_entire_buffer_binding(),
            polygons: polygons_buffer.as_entire_buffer_binding(),
            bvh: bvh_buffer.as_entire_buffer_binding(),
            dir_buffer: dir_buffer.as_entire_buffer_binding(),
            center_buffer: center_buffer.as_entire_buffer_binding(),
            light_buffer: light_buffer.as_entire_buffer_binding(),
            spec_buffer: spec_buffer.as_entire_buffer_binding(),
            surface_buffer: surface_buffer.as_entire_buffer_binding(),
            gbuffer_position: &gbuffer.position_view,
            gbuffer_poly: &gbuffer.poly_view,
        };
        let bind_group_path_splitter = path_splitter::bind_groups::BindGroup0::from_bindings(&state.device, bindings1);

        let bindings_lighting = lighting::bind_groups::BindGroupLayout0 {
            uf: uniform_buffer.as_entire_buffer_binding(),
            polygons: polygons_buffer.as_entire_buffer_binding(),
            bvh: bvh_buffer.as_entire_buffer_binding(),
            dir_buffer: dir_buffer.as_entire_buffer_binding(),
            center_buffer: center_buffer.as_entire_buffer_binding(),
            light_buffer: light_buffer.as_entire_buffer_binding(),
            spec_buffer: spec_buffer.as_entire_buffer_binding(),
            surface_buffer: surface_buffer.as_entire_buffer_binding(),
        };
        let bind_group_lighting = lighting::bind_groups::BindGroup0::from_bindings(&state.device, bindings_lighting);

        let bindings2 = compositor::bind_groups::BindGroupLayout0 {
            light_buffer: light_buffer.as_entire_buffer_binding(),
            center_buffer: center_buffer.as_entire_buffer_binding(),
            output_texture: render_texture.texture_view(),
        };
        let bind_group_compositor = compositor::bind_groups::BindGroup0::from_bindings(&state.device, bindings2);

        let bindings_denoise_pass1 = denoise_pass1::bind_groups::BindGroupLayout0 {
            dir_buffer: dir_buffer.as_entire_buffer_binding(),
            center_buffer: center_buffer.as_entire_buffer_binding(),
            light_buffer: light_buffer.as_entire_buffer_binding(),
            pass1_output: &denoise_tex_a_view,
        };
        let bind_group_denoise_pass1 = denoise_pass1::bind_groups::BindGroup0::from_bindings(&state.device, bindings_denoise_pass1);

        let bindings_denoise_pass2 = denoise_pass2::bind_groups::BindGroupLayout0 {
            dir_buffer: dir_buffer.as_entire_buffer_binding(),
            center_buffer: center_buffer.as_entire_buffer_binding(),
            pass1_input: &denoise_tex_a_view,
            pass2_output: &denoise_tex_b_view,
        };
        let bind_group_denoise_pass2 = denoise_pass2::bind_groups::BindGroup0::from_bindings(&state.device, bindings_denoise_pass2);

        let bindings_denoise_pass3 = denoise_pass3::bind_groups::BindGroupLayout0 {
            dir_buffer: dir_buffer.as_entire_buffer_binding(),
            center_buffer: center_buffer.as_entire_buffer_binding(),
            spec_buffer: spec_buffer.as_entire_buffer_binding(),
            pass2_input: &denoise_tex_b_view,
            output_texture: render_texture.texture_view(),
        };
        let bind_group_denoise_pass3 = denoise_pass3::bind_groups::BindGroup0::from_bindings(&state.device, bindings_denoise_pass3);

        let w = state.size.width as f32;
        let h = state.size.height as f32;
        let aspect = Vec2::new(1.0f32.max(w / h), 1.0f32.max(h / w));
        let pixel_size = 2.0 / w.min(h);
        let camera = Camera::new(Vec3::new(-2.0, 0.9, 0.0), -6.0, 90.0, 1.5, false);

        Self {
            render_texture,
            texture_mapping,
            primary_raster_pipeline,
            primary_vertex_buffer,
            primary_vertex_count,
            gbuffer,
            path_splitter_pipeline,
            lighting_pipeline,
            compositor_pipeline,
            denoise_pass1_pipeline,
            denoise_pass2_pipeline,
            denoise_pass3_pipeline,
            denoise_enabled: true,
            lighting_percent: 1.0,
            bind_group_primary_raster,
            bind_group_path_splitter,
            bind_group_lighting,
            bind_group_compositor,
            bind_group_denoise_pass1,
            bind_group_denoise_pass2,
            bind_group_denoise_pass3,
            denoise_tex_a,
            denoise_tex_a_view,
            denoise_tex_b,
            denoise_tex_b_view,
            uniform_buffer,
            polygons_buffer,
            bvh_buffer,
            dir_buffer,
            center_buffer,
            light_buffer,
            spec_buffer,
            surface_buffer,
            camera,
            start_time: std::time::Instant::now(),
            aspect,
            pixel_size,
            fps_counter: FrameTimeCounter::new(5.0),
            last_frame_instant: std::time::Instant::now(),
            time_accumulator: 0.0,
        }
    }

    fn resize(&mut self, state: &AppState, new_size: PhysicalSize<u32>) {
        self.render_texture.resize(state, new_size.width, new_size.height);
        let w = state.size.width as f32;
        let h = state.size.height as f32;
        self.aspect = Vec2::new(1.0f32.max(w / h), 1.0f32.max(h / w));
        self.pixel_size = 2.0 / w.min(h);

        let (v_width, v_height) = self.render_texture.virtual_size();
        let pixel_count = (v_width * v_height) as u64;

        // Пересоздаем промежуточные буферы под новый виртуальный размер текстуры.
        self.dir_buffer = state.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Dir Buffer"),
            size: pixel_count * 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        self.center_buffer = state.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Center Buffer"),
            size: pixel_count * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        self.light_buffer = state.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Light Buffer"),
            size: pixel_count * 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        self.spec_buffer = state.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Spec Buffer"),
            size: pixel_count * 8,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        self.surface_buffer = state.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Surface Buffer"),
            size: pixel_count * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // Пересоздаём промежуточные текстуры денойзера под новый размер
        self.denoise_tex_a = state.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Denoise Tex A"),
            size: wgpu::Extent3d {
                width: v_width,
                height: v_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        self.denoise_tex_a_view = self.denoise_tex_a.create_view(&Default::default());

        self.denoise_tex_b = state.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Denoise Tex B"),
            size: wgpu::Extent3d {
                width: v_width,
                height: v_height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba16Float,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        self.denoise_tex_b_view = self.denoise_tex_b.create_view(&Default::default());
        self.gbuffer = GBuffer::new(&state.device, v_width, v_height);

        let bindings1 = path_splitter::bind_groups::BindGroupLayout0 {
            uf: self.uniform_buffer.as_entire_buffer_binding(),
            polygons: self.polygons_buffer.as_entire_buffer_binding(),
            bvh: self.bvh_buffer.as_entire_buffer_binding(),
            dir_buffer: self.dir_buffer.as_entire_buffer_binding(),
            center_buffer: self.center_buffer.as_entire_buffer_binding(),
            light_buffer: self.light_buffer.as_entire_buffer_binding(),
            spec_buffer: self.spec_buffer.as_entire_buffer_binding(),
            surface_buffer: self.surface_buffer.as_entire_buffer_binding(),
            gbuffer_position: &self.gbuffer.position_view,
            gbuffer_poly: &self.gbuffer.poly_view,
        };
        self.bind_group_path_splitter = path_splitter::bind_groups::BindGroup0::from_bindings(&state.device, bindings1);

        let bindings_lighting = lighting::bind_groups::BindGroupLayout0 {
            uf: self.uniform_buffer.as_entire_buffer_binding(),
            polygons: self.polygons_buffer.as_entire_buffer_binding(),
            bvh: self.bvh_buffer.as_entire_buffer_binding(),
            dir_buffer: self.dir_buffer.as_entire_buffer_binding(),
            center_buffer: self.center_buffer.as_entire_buffer_binding(),
            light_buffer: self.light_buffer.as_entire_buffer_binding(),
            spec_buffer: self.spec_buffer.as_entire_buffer_binding(),
            surface_buffer: self.surface_buffer.as_entire_buffer_binding(),
        };
        self.bind_group_lighting = lighting::bind_groups::BindGroup0::from_bindings(&state.device, bindings_lighting);

        let bindings2 = compositor::bind_groups::BindGroupLayout0 {
            light_buffer: self.light_buffer.as_entire_buffer_binding(),
            center_buffer: self.center_buffer.as_entire_buffer_binding(),
            output_texture: self.render_texture.texture_view(),
        };
        self.bind_group_compositor = compositor::bind_groups::BindGroup0::from_bindings(&state.device, bindings2);

        let bindings_denoise_pass1 = denoise_pass1::bind_groups::BindGroupLayout0 {
            dir_buffer: self.dir_buffer.as_entire_buffer_binding(),
            center_buffer: self.center_buffer.as_entire_buffer_binding(),
            light_buffer: self.light_buffer.as_entire_buffer_binding(),
            pass1_output: &self.denoise_tex_a_view,
        };
        self.bind_group_denoise_pass1 = denoise_pass1::bind_groups::BindGroup0::from_bindings(&state.device, bindings_denoise_pass1);

        let bindings_denoise_pass2 = denoise_pass2::bind_groups::BindGroupLayout0 {
            dir_buffer: self.dir_buffer.as_entire_buffer_binding(),
            center_buffer: self.center_buffer.as_entire_buffer_binding(),
            pass1_input: &self.denoise_tex_a_view,
            pass2_output: &self.denoise_tex_b_view,
        };
        self.bind_group_denoise_pass2 = denoise_pass2::bind_groups::BindGroup0::from_bindings(&state.device, bindings_denoise_pass2);

        let bindings_denoise_pass3 = denoise_pass3::bind_groups::BindGroupLayout0 {
            dir_buffer: self.dir_buffer.as_entire_buffer_binding(),
            center_buffer: self.center_buffer.as_entire_buffer_binding(),
            spec_buffer: self.spec_buffer.as_entire_buffer_binding(),
            pass2_input: &self.denoise_tex_b_view,
            output_texture: self.render_texture.texture_view(),
        };
        self.bind_group_denoise_pass3 = denoise_pass3::bind_groups::BindGroup0::from_bindings(&state.device, bindings_denoise_pass3);
    }

    fn handle_input(&mut self, state: &AppState, event: &WindowEvent) -> bool {
        match event {
            WindowEvent::KeyboardInput { event: key_event, .. } => {
                if key_event.state == winit::event::ElementState::Pressed {
                    match key_event.physical_key {
                        PhysicalKey::Code(KeyCode::F1) => {
                            let scale = if (self.render_texture.scale_percentage() - 0.5).abs() < 0.01 {
                                1.0
                            } else {
                                0.5
                            };
                            self.render_texture.set_scale(state, scale);
                            self.resize(state, state.size);
                            let (vw, vh) = self.render_texture.virtual_size();
                            println!("🚀 Масштаб рендера: {:>3}%. Разрешение: {}x{}", (scale * 100.0) as u32, vw, vh);
                            return true;
                        }
                        PhysicalKey::Code(KeyCode::F2) => {
                            self.denoise_enabled = !self.denoise_enabled;
                            println!(
                                "🧹 Денойзер: {}",
                                if self.denoise_enabled { "включён" } else { "выключен" }
                            );
                            return true;
                        }
                        PhysicalKey::Code(KeyCode::F3) => {
                            self.render_texture.toggle_pixel_art_mode(state);
                            let (vw, vh) = self.render_texture.virtual_size();
                            let mode = if self.render_texture.use_pixel_art_style() {
                                "Nearest"
                            } else {
                                "Linear"
                            };
                            println!("🎨 Сглаживание: {}. Разрешение: {}x{}", mode, vw, vh);
                            return true;
                        }
                        PhysicalKey::Code(KeyCode::Digit1) => { self.set_lighting_percent(0.1); return true; }
                        PhysicalKey::Code(KeyCode::Digit2) => { self.set_lighting_percent(0.2); return true; }
                        PhysicalKey::Code(KeyCode::Digit3) => { self.set_lighting_percent(0.3); return true; }
                        PhysicalKey::Code(KeyCode::Digit4) => { self.set_lighting_percent(0.4); return true; }
                        PhysicalKey::Code(KeyCode::Digit5) => { self.set_lighting_percent(0.5); return true; }
                        PhysicalKey::Code(KeyCode::Digit6) => { self.set_lighting_percent(0.6); return true; }
                        PhysicalKey::Code(KeyCode::Digit7) => { self.set_lighting_percent(0.7); return true; }
                        PhysicalKey::Code(KeyCode::Digit8) => { self.set_lighting_percent(0.8); return true; }
                        PhysicalKey::Code(KeyCode::Digit9) => { self.set_lighting_percent(0.9); return true; }
                        PhysicalKey::Code(KeyCode::Digit0) => { self.set_lighting_percent(1.0); return true; }
                        _ => {}
                    }
                }
            }
            _ => {}
        }
        self.camera.handle_input(event)
    }

    fn handle_mouse_motion(&mut self, _state: &AppState, dx: f64, dy: f64) {
        self.camera.handle_mouse_motion(dx, dy);
    }

    fn render(
        &mut self,
        state: &AppState,
        view: &wgpu::TextureView,
        encoder: &mut wgpu::CommandEncoder,
    ) {
        let now = std::time::Instant::now();
        let delta_time = now.duration_since(self.last_frame_instant).as_secs_f32();
        self.last_frame_instant = now;
        self.camera.update_position(delta_time);

        self.time_accumulator += delta_time;
        if self.time_accumulator >= 1.0 {
            let avg_fps = self.fps_counter.get_avg_fps(2.0);
            let low_1_fps = self.fps_counter.get_percentile_fps(0.01, 2.0);
            println!("FPS: {:.1} | 1% Low: {:.1}", avg_fps, low_1_fps);
            self.time_accumulator -= 1.0;
        }

        let elapsed = self.start_time.elapsed().as_secs_f32();
        let (v_width, v_height) = self.render_texture.virtual_size();
        let total_pixels = v_width * v_height;
        let lighting_count = ((total_pixels as f32 * self.lighting_percent).round() as u32)
            .clamp(1, total_pixels.max(1));

        // Формируем uniform-данные кадра: камера, время (для seed генератора)
        // и параметры трассировки.
        let uniform_data = path_splitter::Uniform {
            time: elapsed,
            aspect: self.aspect,
            camera_mat: self.camera.rotation_matrix(),
            camera_pos: self.camera.position(),
            camera_zoom: self.camera.zoom(),
            pixel_size: self.pixel_size,
            background_color: Vec3::splat(0.1),
            bounces: 1,
            lighting_percent: self.lighting_percent,
            lighting_count,
            screen_width: v_width,
            screen_height: v_height,
        };

        let mut byte_buffer = encase::UniformBuffer::new(Vec::new());
        byte_buffer.write(&uniform_data).unwrap();
        state.queue.write_buffer(&self.uniform_buffer, 0, &byte_buffer.into_inner());

        let workgroup_x = (v_width + 15) / 16;
        let workgroup_y = (v_height + 15) / 16;
        // Второй шейдер освещения использует workgroup 64.
        let lighting_workgroups = (lighting_count + 63) / 64;

        // ==========================================
        // ШАГ 0: РАСТЕРИЗАЦИЯ — первое попадание камерного луча в G-buffer.
        // ==========================================
        {
            let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("Pass 0: Primary Raster"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.gbuffer.position_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.gbuffer.poly_view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.gbuffer.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                ..Default::default()
            });
            rpass.set_pipeline(&self.primary_raster_pipeline);
            primary_raster::set_bind_groups(&mut rpass, &self.bind_group_primary_raster);
            rpass.set_vertex_buffer(0, self.primary_vertex_buffer.slice(..));
            rpass.draw(0..self.primary_vertex_count, 0..1);
        }

        // ==========================================
        // ШАГ 1: PATH SPLITTER — трассировка одного луча на пиксель.
        // Первое попадание берётся из G-buffer, остальные отскоки идут через BVH.
        // ==========================================
        {
            let mut cpass1 = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Pass 1: Path Splitter"),
                timestamp_writes: None,
            });
            cpass1.set_pipeline(&self.path_splitter_pipeline);
            path_splitter::set_bind_groups(&mut cpass1, &self.bind_group_path_splitter);
            cpass1.dispatch_workgroups(workgroup_x, workgroup_y, 1);
        }

        // ==========================================
        // ШАГ 1.5: LIGHTING — шумное освещение только для выбранных пикселей.
        // ==========================================
        {
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Pass 1.5: Lighting"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.lighting_pipeline);
            lighting::set_bind_groups(&mut cpass, &self.bind_group_lighting);
            cpass.dispatch_workgroups(lighting_workgroups, 1, 1);
        }

        // ==========================================
        // ШАГ 2: ДЕНОЙЗЕР ИЗ ТРЁХ ЭТАПОВ (или простой композитинг, если выключен)
        // ==========================================
        if self.denoise_enabled {
            // Этап 1: сглаживание reflected_light в tex_a
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Pass 2: Denoise Pass 1"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.denoise_pass1_pipeline);
                denoise_pass1::set_bind_groups(&mut cpass, &self.bind_group_denoise_pass1);
                cpass.dispatch_workgroups(workgroup_x, workgroup_y, 1);
            }

            // Этап 2: разреженное сглаживание из tex_a в tex_b
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Pass 3: Denoise Pass 2"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.denoise_pass2_pipeline);
                denoise_pass2::set_bind_groups(&mut cpass, &self.bind_group_denoise_pass2);
                cpass.dispatch_workgroups(workgroup_x, workgroup_y, 1);
            }

            // Этап 3: сборка 9 корзин по очищенным лучам и финальный композитинг
            {
                let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("Pass 4: Denoise Pass 3"),
                    timestamp_writes: None,
                });
                cpass.set_pipeline(&self.denoise_pass3_pipeline);
                denoise_pass3::set_bind_groups(&mut cpass, &self.bind_group_denoise_pass3);
                cpass.dispatch_workgroups(workgroup_x, workgroup_y, 1);
            }
        } else {
            // Простой композитинг без денойзера
            let mut cpass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("Pass 2: Compositor"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.compositor_pipeline);
            compositor::set_bind_groups(&mut cpass, &self.bind_group_compositor);
            cpass.dispatch_workgroups(workgroup_x, workgroup_y, 1);
        }

        // --- ВЫВОД РЕЗУЛЬТАТА НА ЭКРАН (RENDER PASS) ---
        self.texture_mapping.render(
            self.render_texture.render_bind_group(),
            state,
            view,
            encoder,
        );
        self.fps_counter.tick();
    }
}
