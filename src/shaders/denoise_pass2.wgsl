// Проход 2: разреженное пространственное сглаживание уже очищенного света.
// Корзин здесь нет — только похожие направление и длина пути.
enable f16;

// 8 байт на пиксель: направление луча и длина пути.
// Статус пикселя кодируется значением w:
//   > 0  — шумный трассированный путь, w = длина пути;
//   < 0  — чистый трассированный путь (зеркало, свет, фон), w = -длина пути;
//   == 0 — освещение не считалось (пиксель пропущен), направления нет.
struct DirData {
    dir_and_length: vec4<f16>, // xyz: hit_dir, w: signed path_length / 0 для пропущенного
}
@binding(4) @group(0) var<storage, read> dir_buffer: array<DirData>;

struct CenterData {
    normal_and_mat: vec4<f16>,  // xyz: hit_normal, w: hit_mat_type
    // xyz: color, w: расстояние до освещаемой точки (используется в Pass 3).
    color_and_pad: vec4<f16>,
}
@binding(5) @group(0) var<storage, read> center_buffer: array<CenterData>;

// Текстура из первого прохода (rgba16float)
@binding(2) @group(0) var pass1_input: texture_2d<f32>;
// Выход второго прохода (rgba16float)
@binding(3) @group(0) var pass2_output: texture_storage_2d<rgba16float, write>;

// Радиус области соседей в шагах сетки (строки dy = -RADIUS..RADIUS).
// Срез углов и эффективный радиус считаются от него.
const RADIUS: i32 = 3;
// Добавка к радиусу в эффективном радиусе: R_eff = (RADIUS + R_EFF_PAD) * stride.
// В пространственном весе w_spatial = exp(-2 * d^2 / R_eff^2).
const R_EFF_PAD: f32 = 0.5;
// Шаг сетки соседей: 4 для матовых (разреженный, дальний захват),
// 1 для глянцевых (mat_t < 0.35) — плотный.
const STRIDE_DEFAULT: i32 = 4;
const STRIDE_GLOSSY: i32 = 2;
// Порог "матовости": ниже — глянцевые (плотный шаг, строгий k_dir).
const MAT_GLOSSY_THRESHOLD: f32 = 0.35;
// Чувствительность w_depth к разнице длины пути:
// для плотного шага (stride = 1) строже — 100,
// для разреженного (stride > 1) мягче — 50, т.к. соседи дальше.
const DEPTH_SCALE_DENSE: f32 = 100.0;
const DEPTH_SCALE_SPARSE: f32 = 50.0;
// Коэффициент в w_dir = 1 - k_dir * (1 - cos)^3:
// матовые 100 (широкий конус), глянцевые 20000 (почти точное совпадение).
const K_DIR_MATTE: f32 = 100.0;
const K_DIR_GLOSSY: f32 = 20000.0;

// Быстрый целочисленный хэш по координатам пикселя для случайного сдвига на ±1 px.
fn hash2(p: vec2<u32>) -> u32 {
    var v = p.x * 1664525u + p.y * 1013904223u + 374761393u;
    v = (v ^ (v >> 16u)) * 2246822519u;
    v = (v ^ (v >> 13u)) * 3266489917u;
    return v ^ (v >> 16u);
}

@compute @workgroup_size(16, 16)
fn main_denoise_pass2(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let dimensions = textureDimensions(pass2_output);
    if (global_id.x >= dimensions.x || global_id.y >= dimensions.y) { return; }

    let idx = global_id.y * dimensions.x + global_id.x;
    let center_dir_data = dir_buffer[idx];
    let center_signed_length = f32(center_dir_data.dir_and_length.w);

    // Пропущенные пиксели (w == 0) Pass 2 не обрабатывает.
    if (center_signed_length == 0.0) { return; }

    // Чистые пиксели пробрасываем без изменений.
    if (center_signed_length < 0.0) {
        let value = textureLoad(pass1_input, vec2<i32>(global_id.xy), 0).rgb;
        textureStore(pass2_output, vec2<i32>(global_id.xy), vec4f(value, 1.0));
        return;
    }

    // center_buffer читается один раз на пиксель.
    let center_data = center_buffer[idx];
    let mat_t = clamp(abs(f32(center_data.normal_and_mat.w)), 0.0, 1.0);
    let k_dir = select(K_DIR_GLOSSY, K_DIR_MATTE, mat_t >= MAT_GLOSSY_THRESHOLD);

    let stride: i32 = select(STRIDE_DEFAULT, STRIDE_GLOSSY, mat_t < MAT_GLOSSY_THRESHOLD);
    let r_eff = (f32(RADIUS) + R_EFF_PAD) * f32(stride);
    let r_eff_sq = r_eff * r_eff;
    let depth_scale = select(DEPTH_SCALE_DENSE, DEPTH_SCALE_SPARSE, stride > 1);

    let center_path_length = max(center_signed_length, 0.0001);
    let center_dir = normalize(vec3f(
        f32(center_dir_data.dir_and_length.x),
        f32(center_dir_data.dir_and_length.y),
        f32(center_dir_data.dir_and_length.z)
    ));

    // Случайное смещение на -1, 0 или +1 пиксель для разбивки регулярной сетки.
    let h = hash2(global_id.xy);
    let jitter = vec2<i32>(
        i32(h % 3u) - 1,
        i32((h >> 2u) % 3u) - 1
    );

    var accum = vec3f(0.0);
    var weight_sum = 0.0;

    for (var dy = -RADIUS; dy <= RADIUS; dy = dy + 1) {
        let ady = abs(dy);
        // Квадрат RADIUS x RADIUS с 45-градусным срезом углов:
        // при ady < 2 ширина полная, дальше сужается до 1 на краю.
        // let max_dx = select(RADIUS, RADIUS + 1 - ady, ady >= 2);
        // for (var dx = -max_dx; dx <= max_dx; dx = dx + 1) {
        for (var dx = -RADIUS; dx <= RADIUS; dx = dx + 1) {
            var ox = dx * stride;
            var oy = dy * stride;
            // Центральный пиксель не смещаем; при stride = 1 jitter не нужен.
            if (stride > 1 && (dx != 0 || dy != 0)) {
                ox += jitter.x;
                oy += jitter.y;
            }

            let nx = i32(global_id.x) + ox;
            let ny = i32(global_id.y) + oy;

            if (nx < 0 || ny < 0 || nx >= i32(dimensions.x) || ny >= i32(dimensions.y)) {
                continue;
            }

            let n_idx = u32(ny) * dimensions.x + u32(nx);

            // Сначала читаем и проверяем только dir_buffer — до чтения текстуры.
            // Соседи с w <= 0 (чистые или пропущенные) не используются.
            let neighbor_dir_data = dir_buffer[n_idx];
            let signed_length = f32(neighbor_dir_data.dir_and_length.w);
            if (signed_length <= 0.0) { continue; }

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
            let w_depth = max(0.0, 1.0 - diff * diff * depth_scale);
            if (w_depth <= 0.0) { continue; }

            let w_spatial = exp(-2.0 * f32(ox * ox + oy * oy) / r_eff_sq);
            let weight = w_spatial * w_depth * w_dir;
            if (weight <= 0.0001) { continue; }

            let neighbor_irradiance = textureLoad(pass1_input, vec2<i32>(nx, ny), 0).rgb;
            accum += neighbor_irradiance * weight;
            weight_sum += weight;
        }
    }

    let irradiance = accum / max(weight_sum, 0.001);
    textureStore(pass2_output, vec2<i32>(global_id.xy), vec4f(irradiance, 1.0));
}
