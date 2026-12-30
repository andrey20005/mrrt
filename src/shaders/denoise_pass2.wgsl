// Проход 2: разреженный пространственный денойзер (ромб радиуса 3 с шагом STRIDE + jitter ±1 px)
// и финальный композитинг (альбедо + tonemapping).
enable f16;

// 8 байт на пиксель: только направление и длина пути.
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

// Направление зеркального отражения центрального пикселя (читается один раз на пиксель).
struct SpecData {
    spec_dir: vec4<f16>, // xyz: mirror reflection dir, w: 0.0
}
@binding(7) @group(0) var<storage, read> spec_buffer: array<SpecData>;

// Текстура из первого прохода (rgba16float)
@binding(2) @group(0) var pass1_input: texture_2d<f32>;
@binding(3) @group(0) var output_texture: texture_storage_2d<rgba8unorm, write>;

// Шаг сетки: при STRIDE = 4 эффективный радиус = 3 * 4 = 12 пикселей.
const STRIDE: i32 = 4;

// Соседи перебираются двойным циклом по dx, dy по ромбу |dx| + |dy| <= 3:
// квадрат 7x7 со срезанными углами. Точность формы некритична, зато проще и быстрее.
// Массив смещений не нужен — координаты считаются прямо в цикле.
const RADIUS: i32 = 3;

// Пространственный вес Гаусса exp(-2 * d2 / 9) для шага STRIDE=4 по квадрату расстояния d2.
fn gauss_weight(d2: i32) -> f32 {
    switch (d2) {
        case 0: { return 1.0; }
        case 1: { return 0.800737403; }
        case 2: { return 0.641180388; }
        case 4: { return 0.411112291; }
        case 5: { return 0.329192988; }
        case 8: { return 0.169013315; }
        case 9: { return 0.135335283; }
        default: { return 0.0; }
    }
}

// 9 направленных корзин: центр, 4 осевые ближе к нормали и 4 диагональные дальше.
// Прежние коэффициенты дают более высокий вес свету около нормали и не затемняют кадр.
const DIR_COUNT: i32 = 9;
const K_INNER: f32 = 0.515388;
const K_OUTER: f32 = 1.425219;
const C_INNER: f32 = 0.88888896;
const C_OUTER: f32 = 0.4444445;
// Средний косинус по всем 9 корзинам: (1 + 4*C_INNER + 4*C_OUTER) / 9.
const AVG_BIN_COS: f32 = 0.70370376;

// Возвращает номер корзины 0..8 или -1, если луч ниже горизонта.
// Эквивалент выбора максимального dot(nd, bins_dir[i]), но без массива направлений.
fn select_bin(u: f32, v: f32, w: f32) -> i32 {
    if (w < 0.0) { return -1; }

    let U = abs(u);
    let V = abs(v);
    let M = max(U, V);

    let s_center = w;
    let s_inner = C_INNER * (w + K_INNER * M);
    let s_outer = C_OUTER * (w + K_OUTER * (U + V));

    if (s_center >= s_inner && s_center >= s_outer) { return 0; }

    if (s_inner >= s_outer) {
        if (U >= V) {
            return select(2, 1, u >= 0.0);
        }
        return select(4, 3, v >= 0.0);
    }

    if (u >= 0.0) {
        return select(7, 5, v >= 0.0);
    }
    return select(8, 6, v >= 0.0);
}

// Добавляет усреднённый свет корзины с её косинусным весом.
// acc.rgb — накопленная освещённость, acc.w — сумма косинусов занятых корзин.
fn add_bin(acc: vec4f, bin: vec4f, cos_weight: f32) -> vec4f {
    if (bin.w <= 0.001) { return acc; }
    return vec4f(acc.rgb + bin.rgb / bin.w * cos_weight, acc.w + cos_weight);
}

fn ton_mapping(x: vec3f) -> vec3f {
    return x * 1.2 / (x + vec3f(1.0));
}

// Быстрый целочисленный хэш по координатам пикселя для случайного сдвига на ±1 px.
fn hash2(p: vec2<u32>) -> u32 {
    var v = p.x * 1664525u + p.y * 1013904223u + 374761393u;
    v = (v ^ (v >> 16u)) * 2246822519u;
    v = (v ^ (v >> 13u)) * 3266489917u;
    return v ^ (v >> 16u);
}

@compute @workgroup_size(16, 16)
fn main_denoise_pass2(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let dimensions = textureDimensions(output_texture);
    if (global_id.x >= dimensions.x || global_id.y >= dimensions.y) { return; }

    let idx = global_id.y * dimensions.x + global_id.x;
    let center_dir = dir_buffer[idx];
    let center_data = center_buffer[idx];

    let center_color = vec3f(
        f32(center_data.color_and_pad.x),
        f32(center_data.color_and_pad.y),
        f32(center_data.color_and_pad.z)
    );

    // Если шума не было (зеркало / прямой свет), не размываем во втором проходе.
    if (center_dir.dir_and_length.w < 0.0) {
        let center_irradiance = textureLoad(pass1_input, vec2<i32>(global_id.xy), 0).rgb;
        let final_color = ton_mapping(center_color * center_irradiance);
        let clamped_color = max(vec3f(0.0), min(vec3f(1.0), final_color));
        textureStore(output_texture, vec2<i32>(global_id.xy), vec4f(clamped_color, 1.0));
        return;
    }

    let center_normal = normalize(vec3f(
        f32(center_data.normal_and_mat.x),
        f32(center_data.normal_and_mat.y),
        f32(center_data.normal_and_mat.z)
    ));
    let center_path_length = max(abs(f32(center_dir.dir_and_length.w)), 0.0001);
    // Тип материала: 0 — зеркало, 1 — матовый, между 0 и 1 — полуматовый.
    // У односторонних поверхностей знак отрицательный, поэтому берём модуль.
    let mat_t = clamp(abs(f32(center_data.normal_and_mat.w)), 0.0, 1.0);

    // Локальный базис вокруг нормали и те же 9 корзин, что и в первом проходе.
    let up = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(center_normal.x) > 0.9);
    let tangent = normalize(cross(up, center_normal));
    let bitangent = cross(center_normal, tangent);

    // Направление зеркального отражения для сужения корзин полуматовых поверхностей.
    let spec_data = spec_buffer[idx].spec_dir;
    let spec_raw = vec3f(f32(spec_data.x), f32(spec_data.y), f32(spec_data.z));
    let spec_len = length(spec_raw);
    let spec_dir = select(center_normal, spec_raw / max(spec_len, 0.0001), spec_len > 0.0001);

    // Базовые направления 9 корзин (для матовой поверхности, t = 1).
    // Для полуматовых смешиваем их с зеркальным направлением: при t -> 0
    // все корзины стягиваются к блику, при t = 1 остаются диффузными.
    let base0 = center_normal;
    let base1 = normalize(center_normal + K_INNER * tangent);
    let base2 = normalize(center_normal - K_INNER * tangent);
    let base3 = normalize(center_normal + K_INNER * bitangent);
    let base4 = normalize(center_normal - K_INNER * bitangent);
    let base5 = normalize(center_normal + K_OUTER * (tangent + bitangent));
    let base6 = normalize(center_normal + K_OUTER * (tangent - bitangent));
    let base7 = normalize(center_normal - K_OUTER * (tangent - bitangent));
    let base8 = normalize(center_normal - K_OUTER * (tangent + bitangent));

    let bin_dir0 = normalize(mix(spec_dir, base0, mat_t));
    let bin_dir1 = normalize(mix(spec_dir, base1, mat_t));
    let bin_dir2 = normalize(mix(spec_dir, base2, mat_t));
    let bin_dir3 = normalize(mix(spec_dir, base3, mat_t));
    let bin_dir4 = normalize(mix(spec_dir, base4, mat_t));
    let bin_dir5 = normalize(mix(spec_dir, base5, mat_t));
    let bin_dir6 = normalize(mix(spec_dir, base6, mat_t));
    let bin_dir7 = normalize(mix(spec_dir, base7, mat_t));
    let bin_dir8 = normalize(mix(spec_dir, base8, mat_t));
    let is_matte = mat_t >= 0.999;

    // 9 отдельных аккумуляторов вместо массива: x,y,z — свет * вес, w — сумма весов.
    var bin0 = vec4f(0.0);
    var bin1 = vec4f(0.0);
    var bin2 = vec4f(0.0);
    var bin3 = vec4f(0.0);
    var bin4 = vec4f(0.0);
    var bin5 = vec4f(0.0);
    var bin6 = vec4f(0.0);
    var bin7 = vec4f(0.0);
    var bin8 = vec4f(0.0);

    // Случайное смещение на -1, 0 или +1 пиксель по каждой оси для разбивки регулярной сетки.
    let h = hash2(global_id.xy);
    let jitter = vec2<i32>(
        i32(h % 3u) - 1,
        i32((h >> 2u) % 3u) - 1
    );

    for (var dy = -RADIUS; dy <= RADIUS; dy = dy + 1) {
        for (var dx = -RADIUS; dx <= RADIUS; dx = dx + 1) {
            if (abs(dx) + abs(dy) > 3) { continue; }
            let d2 = dx * dx + dy * dy;

            var offset = vec2<i32>(dx, dy) * STRIDE;
            // Центральный пиксель не смещаем, чтобы он всегда учитывался с весом 1.
            if (d2 != 0) {
                offset += jitter;
            }

            let nx = i32(global_id.x) + offset.x;
            let ny = i32(global_id.y) + offset.y;

            if (nx < 0 || ny < 0 || nx >= i32(dimensions.x) || ny >= i32(dimensions.y)) {
                continue;
            }

            let n_idx = u32(ny) * dimensions.x + u32(nx);
            let neighbor_dir_data = dir_buffer[n_idx];
            let signed_length = f32(neighbor_dir_data.dir_and_length.w);

            // Не подмешиваем к зашумлённому пикселю чистые нешумные пиксели (зеркала и т.п.)
            if (signed_length < 0.0) {
                continue;
            }
            let neighbor_path_length = max(signed_length, 0.0001);

            // Направление луча после первого шумного отскока — раскладываем по корзинам.
            // Нормаль соседа не используется: смешиваем только по расстоянию, глубине и направлению.
            let neighbor_dir = vec3f(
                f32(neighbor_dir_data.dir_and_length.x),
                f32(neighbor_dir_data.dir_and_length.y),
                f32(neighbor_dir_data.dir_and_length.z)
            );
            let u = dot(neighbor_dir, tangent);
            let v = dot(neighbor_dir, bitangent);
            let w = dot(neighbor_dir, center_normal);
            var bin_idx: i32 = -1;
            if (is_matte) {
                bin_idx = select_bin(u, v, w);
            } else if (w >= 0.0) {
                // Для полуматовых корзины уже повёрнуты к блику, симметрия
                // относительно базиса нарушена — ищем максимум по 9 dot.
                var best = dot(neighbor_dir, bin_dir0);
                bin_idx = 0;
                let s1 = dot(neighbor_dir, bin_dir1);
                if (s1 > best) { best = s1; bin_idx = 1; }
                let s2 = dot(neighbor_dir, bin_dir2);
                if (s2 > best) { best = s2; bin_idx = 2; }
                let s3 = dot(neighbor_dir, bin_dir3);
                if (s3 > best) { best = s3; bin_idx = 3; }
                let s4 = dot(neighbor_dir, bin_dir4);
                if (s4 > best) { best = s4; bin_idx = 4; }
                let s5 = dot(neighbor_dir, bin_dir5);
                if (s5 > best) { best = s5; bin_idx = 5; }
                let s6 = dot(neighbor_dir, bin_dir6);
                if (s6 > best) { best = s6; bin_idx = 6; }
                let s7 = dot(neighbor_dir, bin_dir7);
                if (s7 > best) { best = s7; bin_idx = 7; }
                let s8 = dot(neighbor_dir, bin_dir8);
                if (s8 > best) { best = s8; bin_idx = 8; }
            }
            if (bin_idx < 0) { continue; }

            // Вес по длине пути (глубине)
            let diff = neighbor_path_length / center_path_length - 1.0;
            let w_depth = max(0.0, 1.0 - diff * diff * 100.0);

            let weight = gauss_weight(d2) * w_depth;
            if (weight <= 0.0001) { continue; }

            let neighbor_irradiance = textureLoad(pass1_input, vec2<i32>(nx, ny), 0).rgb;
            let contribution = vec4f(neighbor_irradiance, 1.0) * weight;
            switch (bin_idx) {
                case 0: { bin0 += contribution; }
                case 1: { bin1 += contribution; }
                case 2: { bin2 += contribution; }
                case 3: { bin3 += contribution; }
                case 4: { bin4 += contribution; }
                case 5: { bin5 += contribution; }
                case 6: { bin6 += contribution; }
                case 7: { bin7 += contribution; }
                case 8: { bin8 += contribution; }
                default: {}
            }
        }
    }

    // Усредняем каждую корзину и применяем косинусный вес направления.
    // Делим на сумму косинусов занятых корзин, чтобы яркость не прыгала при смене
    // заполненности корзин между кадрами.
    var acc = vec4f(0.0);
    acc = add_bin(acc, bin0, 1.0);
    acc = add_bin(acc, bin1, C_INNER);
    acc = add_bin(acc, bin2, C_INNER);
    acc = add_bin(acc, bin3, C_INNER);
    acc = add_bin(acc, bin4, C_INNER);
    acc = add_bin(acc, bin5, C_OUTER);
    acc = add_bin(acc, bin6, C_OUTER);
    acc = add_bin(acc, bin7, C_OUTER);
    acc = add_bin(acc, bin8, C_OUTER);
    let final_irradiance = acc.rgb / max(acc.w, 0.001);

    var final_color = ton_mapping(final_irradiance * center_color);
    final_color = max(vec3f(0.0), min(vec3f(1.0), final_color));

    textureStore(output_texture, vec2<i32>(global_id.xy), vec4f(final_color, 1.0));
}
