// Проход 1: пространственное сглаживание reflected_light среди соседей
// с похожим направлением и длиной пути. Корзин здесь нет.
enable f16;

// 8 байт на пиксель: направление луча и длина пути.
// Знак длины пути кодирует шумность: положительная — шумный путь, отрицательная — чистый.
struct DirData {
    dir_and_length: vec4<f16>, // xyz: hit_dir, w: signed path_length
}
@binding(4) @group(0) var<storage, read> dir_buffer: array<DirData>;

struct CenterData {
    normal_and_mat: vec4<f16>,  // xyz: hit_normal, w: hit_mat_type
    color_and_pad: vec4<f16>,   // xyz: color, w: 0.0
}
@binding(5) @group(0) var<storage, read> center_buffer: array<CenterData>;

// 8 байт на пиксель: отражённый свет и флаг шума.
struct LightData {
    light_and_noisy: vec4<f16>, // xyz: reflected_light, w: has_noisy
}
@binding(6) @group(0) var<storage, read> light_buffer: array<LightData>;

// Выход первого прохода — очищенный свет в HDR-текстуру.
@binding(3) @group(0) var pass1_output: texture_storage_2d<rgba16float, write>;

// Радиус окна в пикселях: перебор идёт квадратом (2*RADIUS+1) x (2*RADIUS+1).
const RADIUS: i32 = 2;
// R_eff = RADIUS * sqrt(2), квадрат — 2 * RADIUS^2.
// Считается от RADIUS, чтобы радиус можно было менять без ручной правки веса.
// Чувствительность к разнице длины пути:
// w_depth = max(0, 1 - diff^2 * DEPTH_SCALE). Больше — строже (быстрее отсекает).
const DEPTH_SCALE: f32 = 100.0;
// Порог "матовости": mat_t < 0.35 — глянцевые (строгий k_dir), иначе матовые.
const MAT_GLOSSY_THRESHOLD: f32 = 0.35;
// Коэффициент в w_dir = 1 - k_dir * (1 - cos)^3:
// для матовых 100 (широкий конус направлений),
// для глянцевых 20000 (почти точное совпадение направлений).
const K_DIR_MATTE: f32 = 100.0;
const K_DIR_GLOSSY: f32 = 20000.0;

@compute @workgroup_size(16, 16)
fn main_denoise_pass1(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let dimensions = textureDimensions(pass1_output);
    if (global_id.x >= dimensions.x || global_id.y >= dimensions.y) { return; }

    let idx = global_id.y * dimensions.x + global_id.x;
    let center_dir_data = dir_buffer[idx];
    let center_signed_length = f32(center_dir_data.dir_and_length.w);

    // Чистые пиксели (зеркала, прямой свет, фон) пробрасываем без изменений.
    if (center_signed_length < 0.0) {
        let center_light = light_buffer[idx];
        let center_reflected = vec3f(
            f32(center_light.light_and_noisy.x),
            f32(center_light.light_and_noisy.y),
            f32(center_light.light_and_noisy.z)
        );
        textureStore(pass1_output, vec2<i32>(global_id.xy), vec4f(center_reflected, 1.0));
        return;
    }

    // center_buffer читается один раз на пиксель.
    let center_data = center_buffer[idx];
    let mat_t = clamp(abs(f32(center_data.normal_and_mat.w)), 0.0, 1.0);
    let k_dir = select(K_DIR_GLOSSY, K_DIR_MATTE, mat_t >= MAT_GLOSSY_THRESHOLD);

    let center_path_length = max(center_signed_length, 0.0001);
    let center_dir = normalize(vec3f(
        f32(center_dir_data.dir_and_length.x),
        f32(center_dir_data.dir_and_length.y),
        f32(center_dir_data.dir_and_length.z)
    ));

    let r_eff_sq = 2.0 * f32(RADIUS * RADIUS);

    var accum = vec3f(0.0);
    var weight_sum = 0.0;

    // 5x5, шаг 1, R_eff^2 = 8.0.
    for (var dy = -RADIUS; dy <= RADIUS; dy = dy + 1) {
        for (var dx = -RADIUS; dx <= RADIUS; dx = dx + 1) {
            let nx = i32(global_id.x) + dx;
            let ny = i32(global_id.y) + dy;

            if (nx < 0 || ny < 0 || nx >= i32(dimensions.x) || ny >= i32(dimensions.y)) {
                continue;
            }

            let n_idx = u32(ny) * dimensions.x + u32(nx);

            // Сначала читаем и проверяем только dir_buffer — до чтения света.
            let neighbor_dir_data = dir_buffer[n_idx];
            let signed_length = f32(neighbor_dir_data.dir_and_length.w);
            if (signed_length < 0.0) { continue; }

            let neighbor_dir = vec3f(
                f32(neighbor_dir_data.dir_and_length.x),
                f32(neighbor_dir_data.dir_and_length.y),
                f32(neighbor_dir_data.dir_and_length.z)
            );

            let cos_dir = clamp(dot(center_dir, neighbor_dir), -1.0, 1.0);
            let d = 1.0 - cos_dir;
            let w_dir = 1.0 - k_dir * d * d * d;
            if (w_dir <= 0.0) { continue; }

            let neighbor_path_length = max(signed_length, 0.0001);
            let diff = neighbor_path_length / center_path_length - 1.0;
            let w_depth = max(0.0, 1.0 - diff * diff * DEPTH_SCALE);
            if (w_depth <= 0.0) { continue; }

            let w_spatial = exp(-2.0 * f32(dx * dx + dy * dy) / r_eff_sq);
            let weight = w_spatial * w_depth * w_dir;
            if (weight <= 0.0001) { continue; }

            let neighbor_light = light_buffer[n_idx];
            let neighbor_reflected = vec3f(
                f32(neighbor_light.light_and_noisy.x),
                f32(neighbor_light.light_and_noisy.y),
                f32(neighbor_light.light_and_noisy.z)
            );

            accum += neighbor_reflected * weight;
            weight_sum += weight;
        }
    }

    let irradiance = accum / max(weight_sum, 0.001);
    textureStore(pass1_output, vec2<i32>(global_id.xy), vec4f(irradiance, 1.0));
}
