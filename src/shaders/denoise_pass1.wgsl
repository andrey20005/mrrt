enable f16;

struct DirData {
    // xyz: нормализованное направление отражённого луча; w: знаковая длина пути
    dir_and_length: vec4<f16>,
}

struct CenterData {
    // xyz: нормаль; w: тип материала t
    normal_and_mat: vec4<f16>,
    // xyz: цвет/альбедо; w: глубина до освещаемой точки
    color_and_pad: vec4<f16>,
}

struct LightData {
    // xyz: линейный HDR-свет; w: статус пикселя
    light_and_noisy: vec4<f16>,
}

@group(0) @binding(3) var pass1_output: texture_storage_2d<rgba16float, write>;
@group(0) @binding(4) var<storage, read> dir_buffer: array<DirData>;
@group(0) @binding(5) var<storage, read> center_buffer: array<CenterData>;
@group(0) @binding(6) var<storage, read> light_buffer: array<LightData>;

// Достаточно менять только эту константу (остальные размеры подстроятся сами)
const RADIUS: i32 = 3;

const WG_DIM: u32 = 16u;
const WG_SIZE: u32 = WG_DIM * WG_DIM;
const TILE_DIM: u32 = WG_DIM + u32(RADIUS) * 2u;
const TILE_SIZE: u32 = TILE_DIM * TILE_DIM;

// Коэффициент -2 / (2 * RADIUS^2) = -1 / RADIUS^2 для экспоненты пространственного веса
const SPATIAL_DECAY: f32 = -1.0 / f32(RADIUS * RADIUS);

// Кэш dir_buffer в разделяемой памяти воркгруппы под текущий RADIUS
var<workgroup> tile_dir: array<vec4<f16>, TILE_SIZE>;

@compute @workgroup_size(16, 16)
fn main_denoise_pass1(
    @builtin(global_invocation_id) global_id: vec3<u32>,
    @builtin(local_invocation_id) local_id: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
    @builtin(workgroup_id) group_id: vec3<u32>,
) {
    let dims = textureDimensions(pass1_output);

    // Координаты левого верхнего угла тайла в глобальном пространстве кадра
    let tile_origin = vec2<i32>(group_id.xy * WG_DIM) - vec2<i32>(RADIUS);

    // Кооперативная загрузка тайла в shared-память силами 256 потоков группы
    for (var i = local_idx; i < TILE_SIZE; i += WG_SIZE) {
        let tx = i32(i % TILE_DIM);
        let ty = i32(i / TILE_DIM);
        let gx = tile_origin.x + tx;
        let gy = tile_origin.y + ty;

        if (gx >= 0 && gx < i32(dims.x) && gy >= 0 && gy < i32(dims.y)) {
            tile_dir[i] = dir_buffer[u32(gy) * dims.x + u32(gx)].dir_and_length;
        } else {
            // За границами экрана ставим w = 0, чтобы сосед автоматически отбрасывался
            tile_dir[i] = vec4<f16>(0.0h);
        }
    }

    workgroupBarrier();

    // Отсекаем потоки за пределами виртуального экрана
    if (global_id.x >= dims.x || global_id.y >= dims.y) {
        return;
    }

    // Локальные координаты центрального пикселя внутри тайла
    let lx = local_id.x + u32(RADIUS);
    let ly = local_id.y + u32(RADIUS);
    let center_dir_data = vec4<f32>(tile_dir[ly * TILE_DIM + lx]);
    let center_len = center_dir_data.w;

    // w == 0: шумный пиксель без сэмпла освещения — ничего не пишем
    if (center_len == 0.0) {
        return;
    }

    let idx = global_id.y * dims.x + global_id.x;

    // w < 0: чистый пиксель (зеркало, свет, фон) — копируем свет без изменений
    if (center_len < 0.0) {
        let light = vec3<f32>(light_buffer[idx].light_and_noisy.xyz);
        textureStore(pass1_output, vec2<i32>(global_id.xy), vec4<f32>(light, 1.0));
        return;
    }

    // Определяем строгость направленного фильтра по шероховатости материала (глянец vs матовый)
    let mat_raw = f32(center_buffer[idx].normal_and_mat.w);
    let mat_t = clamp(abs(mat_raw), 0.0, 1.0);
    let k_dir = select(100.0, 20000.0, mat_t < 0.35);

    // Нормализуем направление центрального пикселя (в буфере оно хранится в f16)
    let center_dir = normalize(center_dir_data.xyz);
    let inv_center_len = 1.0 / center_len;

    var sum_light = vec3<f32>(0.0);
    var sum_weight = 0.0;

    // Проход по окну вокруг центрального пикселя
    for (var dy = -RADIUS; dy <= RADIUS; dy += 1) {
        let sy = u32(i32(ly) + dy);
        let tile_row = sy * TILE_DIM;
        let dy2 = dy * dy;
        let gy = u32(i32(global_id.y) + dy);
        let global_row = gy * dims.x;

        for (var dx = -RADIUS; dx <= RADIUS; dx += 1) {
            let sx = u32(i32(lx) + dx);
            let n_dir_data = vec4<f32>(tile_dir[tile_row + sx]);
            let n_len = n_dir_data.w;

            // Отбрасываем чистые пиксели и пиксели без сэмпла до чтения light_buffer
            if (n_len <= 0.0) {
                continue;
            }

            // Вес по разнице длин путей от камеры
            let len_diff = n_len * inv_center_len - 1.0;
            let w_len = 1.0 - len_diff * len_diff * 100.0;
            if (w_len <= 0.0) {
                continue;
            }

            // Вес по углу между отражёнными лучами
            let cos_theta = dot(center_dir, n_dir_data.xyz);
            let one_minus_cos = max(0.0, 1.0 - cos_theta);
            let w_dir = 1.0 - k_dir * (one_minus_cos * one_minus_cos * one_minus_cos);
            if (w_dir <= 0.0) {
                continue;
            }

            let w_spatial = exp(f32(dx * dx + dy2) * SPATIAL_DECAY);
            let weight = w_spatial * w_len * w_dir;

            let gx = u32(i32(global_id.x) + dx);
            let n_light = vec3<f32>(light_buffer[global_row + gx].light_and_noisy.xyz);

            sum_light += n_light * weight;
            sum_weight += weight;
        }
    }

    // Защита от деления на ноль, если все соседи были отброшены
    let final_light = select(
        vec3<f32>(light_buffer[idx].light_and_noisy.xyz),
        sum_light / sum_weight,
        sum_weight > 0.0
    );

    textureStore(pass1_output, vec2<i32>(global_id.xy), vec4<f32>(final_light, 1.0));
}
