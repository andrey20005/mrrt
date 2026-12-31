// Проход 3: один раз собирает 9 направленных корзин по уже очищенным лучам
// и выполняет финальный композитинг (альбедо + tonemapping).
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
    // xyz: color, w: расстояние от камеры до освещаемой точки.
    color_and_pad: vec4<f16>,
}
@binding(5) @group(0) var<storage, read> center_buffer: array<CenterData>;

// Направление зеркального отражения (нужно только для полуматовых поверхностей).
struct SpecData {
    spec_dir: vec4<f16>, // xyz: mirror reflection dir, w: 0.0
}
@binding(7) @group(0) var<storage, read> spec_buffer: array<SpecData>;

// Текстура из второго прохода (rgba16float)
@binding(2) @group(0) var pass2_input: texture_2d<f32>;
@binding(3) @group(0) var output_texture: texture_storage_2d<rgba8unorm, write>;

// Радиус области соседей в пикселях (шаг 1, без jitter).
// Срез углов и эффективный радиус считаются от него.
const RADIUS: i32 = 3;
// Добавка к радиусу в эффективном радиусе: R_eff = RADIUS + R_EFF_PAD.
// В пространственном весе w_spatial = exp(-2 * (dx^2 + dy^2) / R_eff^2).
const R_EFF_PAD: f32 = 0.5;
// Чувствительность к разнице длины пути:
// w_depth = max(0, 1 - diff^2 * DEPTH_SCALE).
const DEPTH_SCALE: f32 = 100.0;

// 9 направленных корзин: центр, 4 осевые ближе к нормали и 4 диагональные дальше.
// K_INNER / K_OUTER — наклон (тангенс угла) оси/диагонали корзины от нормали.
// C_INNER / C_OUTER — косинус этого наклона (вес корзины при усреднении).
const K_INNER: f32 = 0.515388;
const K_OUTER: f32 = 1.425219;
const C_INNER: f32 = 0.88888896;
const C_OUTER: f32 = 0.4444445;
// Средний косинус по всем 9 корзинам: (1 + 4*C_INNER + 4*C_OUTER) / 9.
// Нужен для нормировки итоговой освещённости при смешивании с mat_t.
const AVG_BIN_COS: f32 = 0.70370376;

// Возвращает номер корзины 0..8 или -1, если луч ниже горизонта.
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
fn add_bin(acc: vec4f, bin: vec4f, cos_weight: f32) -> vec4f {
    if (bin.w <= 0.001) { return acc; }
    return vec4f(acc.rgb + bin.rgb / bin.w * cos_weight, acc.w + cos_weight);
}

fn ton_mapping(x: vec3f) -> vec3f {
    return x * 1.2 / (x + vec3f(1.0));
}

@compute @workgroup_size(16, 16)
fn main_denoise_pass3(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let dimensions = textureDimensions(output_texture);
    if (global_id.x >= dimensions.x || global_id.y >= dimensions.y) { return; }

    let idx = global_id.y * dimensions.x + global_id.x;
    let center_dir_data = dir_buffer[idx];
    let center_signed_length = f32(center_dir_data.dir_and_length.w);

    // center_buffer читается один раз на пиксель.
    let center_data = center_buffer[idx];
    let center_color = vec3f(
        f32(center_data.color_and_pad.x),
        f32(center_data.color_and_pad.y),
        f32(center_data.color_and_pad.z)
    );

    // Чистые пиксели пробрасываем без изменений.
    if (center_signed_length < 0.0) {
        let center_irradiance = textureLoad(pass2_input, vec2<i32>(global_id.xy), 0).rgb;
        let final_color = ton_mapping(center_color * center_irradiance);
        let clamped_color = max(vec3f(0.0), min(vec3f(1.0), final_color));
        textureStore(output_texture, vec2<i32>(global_id.xy), vec4f(clamped_color, 1.0));
        return;
    }

    let is_reconstructed = center_signed_length == 0.0;

    let center_normal = normalize(vec3f(
        f32(center_data.normal_and_mat.x),
        f32(center_data.normal_and_mat.y),
        f32(center_data.normal_and_mat.z)
    ));
    let mat_t = clamp(abs(f32(center_data.normal_and_mat.w)), 0.0, 1.0);

    let center_path_length = max(center_signed_length, 0.0001);
    let center_depth = max(f32(center_data.color_and_pad.w), 0.0001);
    let r_eff = f32(RADIUS) + R_EFF_PAD;
    let r_eff_sq = r_eff * r_eff;

    // Локальный базис вокруг нормали
    let up = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(center_normal.x) > 0.9);
    let tangent = normalize(cross(up, center_normal));
    let bitangent = cross(center_normal, tangent);

    let is_matte = mat_t >= 0.999;
    let norm_cos = mix(1.0, AVG_BIN_COS, mat_t);

    // Направления корзин нужны только для полуматовых поверхностей.
    var bin_dir0 = center_normal;
    var bin_dir1 = center_normal;
    var bin_dir2 = center_normal;
    var bin_dir3 = center_normal;
    var bin_dir4 = center_normal;
    var bin_dir5 = center_normal;
    var bin_dir6 = center_normal;
    var bin_dir7 = center_normal;
    var bin_dir8 = center_normal;

    if (!is_matte) {
        let spec_data = spec_buffer[idx].spec_dir;
        let spec_raw = vec3f(f32(spec_data.x), f32(spec_data.y), f32(spec_data.z));
        let spec_len = length(spec_raw);
        let spec_dir = select(center_normal, spec_raw / max(spec_len, 0.0001), spec_len > 0.0001);

        let base0 = center_normal;
        let base1 = normalize(center_normal + K_INNER * tangent);
        let base2 = normalize(center_normal - K_INNER * tangent);
        let base3 = normalize(center_normal + K_INNER * bitangent);
        let base4 = normalize(center_normal - K_INNER * bitangent);
        let base5 = normalize(center_normal + K_OUTER * (tangent + bitangent));
        let base6 = normalize(center_normal + K_OUTER * (tangent - bitangent));
        let base7 = normalize(center_normal - K_OUTER * (tangent - bitangent));
        let base8 = normalize(center_normal - K_OUTER * (tangent + bitangent));

        bin_dir0 = normalize(mix(spec_dir, base0, mat_t));
        bin_dir1 = normalize(mix(spec_dir, base1, mat_t));
        bin_dir2 = normalize(mix(spec_dir, base2, mat_t));
        bin_dir3 = normalize(mix(spec_dir, base3, mat_t));
        bin_dir4 = normalize(mix(spec_dir, base4, mat_t));
        bin_dir5 = normalize(mix(spec_dir, base5, mat_t));
        bin_dir6 = normalize(mix(spec_dir, base6, mat_t));
        bin_dir7 = normalize(mix(spec_dir, base7, mat_t));
        bin_dir8 = normalize(mix(spec_dir, base8, mat_t));
    }

    // 9 отдельных аккумуляторов: x,y,z — свет * вес, w — сумма весов.
    var bin0 = vec4f(0.0);
    var bin1 = vec4f(0.0);
    var bin2 = vec4f(0.0);
    var bin3 = vec4f(0.0);
    var bin4 = vec4f(0.0);
    var bin5 = vec4f(0.0);
    var bin6 = vec4f(0.0);
    var bin7 = vec4f(0.0);
    var bin8 = vec4f(0.0);

    for (var dy = -RADIUS; dy <= RADIUS; dy = dy + 1) {
        let ady = abs(dy);
        // Квадрат RADIUS x RADIUS с 45-градусным срезом углов:
        // при ady < 2 ширина полная, дальше сужается до 1 на краю.
        // let max_dx = select(RADIUS, RADIUS + 1 - ady, ady >= 2);
        // for (var dx = -max_dx; dx <= max_dx; dx = dx + 1) {
        for (var dx = -RADIUS; dx <= RADIUS; dx = dx + 1) {
            let nx = i32(global_id.x) + dx;
            let ny = i32(global_id.y) + dy;

            if (nx < 0 || ny < 0 || nx >= i32(dimensions.x) || ny >= i32(dimensions.y)) {
                continue;
            }

            let n_idx = u32(ny) * dimensions.x + u32(nx);

            // Сначала читаем и проверяем только dir_buffer — до чтения света.
            // Соседи с w <= 0 (чистые или пропущенные) не используются.
            let neighbor_dir_data = dir_buffer[n_idx];
            let signed_length = f32(neighbor_dir_data.dir_and_length.w);
            if (signed_length <= 0.0) { continue; }

            let neighbor_dir = vec3f(
                f32(neighbor_dir_data.dir_and_length.x),
                f32(neighbor_dir_data.dir_and_length.y),
                f32(neighbor_dir_data.dir_and_length.z)
            );

            var w_depth: f32;
            if (is_reconstructed) {
                // У пропущенного пикселя нет своего направления и длины пути:
                // отсекаем соседей по нормали, материалу и дистанции до точки.
                let neighbor_center = center_buffer[n_idx];
                let neighbor_normal = vec3f(
                    f32(neighbor_center.normal_and_mat.x),
                    f32(neighbor_center.normal_and_mat.y),
                    f32(neighbor_center.normal_and_mat.z)
                );
                if (dot(center_normal, neighbor_normal) < 0.9) { continue; }
                let neighbor_mat_t = clamp(abs(f32(neighbor_center.normal_and_mat.w)), 0.0, 1.0);
                if (abs(mat_t - neighbor_mat_t) > 0.1) { continue; }
                let neighbor_depth = max(f32(neighbor_center.color_and_pad.w), 0.0001);
                let diff = neighbor_depth / center_depth - 1.0;
                w_depth = max(0.0, 1.0 - diff * diff * DEPTH_SCALE);
            } else {
                let neighbor_path_length = max(signed_length, 0.0001);
                let diff = neighbor_path_length / center_path_length - 1.0;
                w_depth = max(0.0, 1.0 - diff * diff * DEPTH_SCALE);
            }
            if (w_depth <= 0.0) { continue; }

            // Определяем корзину до чтения света.
            let u = dot(neighbor_dir, tangent);
            let v = dot(neighbor_dir, bitangent);
            let wn = dot(neighbor_dir, center_normal);
            var bin_idx: i32 = -1;
            if (is_matte) {
                bin_idx = select_bin(u, v, wn);
            } else if (wn >= 0.0) {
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

            let w_spatial = exp(-2.0 * f32(dx * dx + dy * dy) / r_eff_sq);
            let weight = w_spatial * w_depth;
            if (weight <= 0.0001) { continue; }

            let neighbor_irradiance = textureLoad(pass2_input, vec2<i32>(nx, ny), 0).rgb;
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

    // Усредняем корзины с косинусными весами и нормируем на сумму занятых корзин.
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
    let final_irradiance = acc.rgb * (norm_cos / max(acc.w, 0.001));

    var final_color = ton_mapping(final_irradiance * center_color);
    final_color = max(vec3f(0.0), min(vec3f(1.0), final_color));

    textureStore(output_texture, vec2<i32>(global_id.xy), vec4f(final_color, 1.0));
}
