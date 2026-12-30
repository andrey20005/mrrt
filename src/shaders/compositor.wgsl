// Второй проход: сборка финального изображения из буферов трассировки.
// main_pass2 — без денойзера, main_denoise — пространственно-направленный денойзер.
enable f16;

// Ровно 16 байт на пиксель.
struct NeighborDataCompact {
    light_and_noisy: vec4<f16>, // xyz: reflected_light, w: has_noisy
    dir_and_length: vec4<f16>,  // xyz: hit_dir, w: path_length
}
@binding(4) @group(0) var<storage, read> compact_buffer: array<NeighborDataCompact>;

// Ровно 16 байт на пиксель.
struct CenterData {
    normal_and_mat: vec4<f16>,  // xyz: hit_normal, w: hit_mat_type
    color_and_pad: vec4<f16>,   // xyz: color, w: 0.0
}
@binding(5) @group(0) var<storage, read> center_buffer: array<CenterData>;

@binding(3) @group(0) var output_texture: texture_storage_2d<rgba8unorm, write>;

// Простой tonemapping, переводящий HDR-цвет в [0, 1].
fn ton_mapping(x: vec3f) -> vec3f {
    return x * 1.2 / (x + vec3f(1.0));
}

// КОМПОЗИТИНГ БЕЗ ДЕНОЙЗЕРА: цвет точки умножается на накопленный свет.
@compute @workgroup_size(16, 16)
fn main_pass2(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let dimensions = textureDimensions(output_texture);
    if (global_id.x >= dimensions.x || global_id.y >= dimensions.y) { return; }

    let idx = global_id.y * dimensions.x + global_id.x;
    let center_compact = compact_buffer[idx];
    let center_data = center_buffer[idx];

    let center_color = vec3f(
        f32(center_data.color_and_pad.x),
        f32(center_data.color_and_pad.y),
        f32(center_data.color_and_pad.z)
    );
    let center_reflected = vec3f(
        f32(center_compact.light_and_noisy.x),
        f32(center_compact.light_and_noisy.y),
        f32(center_compact.light_and_noisy.z)
    );

    // Базовая сборка цвета
    var final_color = center_color * center_reflected;

    // Применяем tonemapping
    final_color = ton_mapping(final_color);

    // Ограничиваем диапазон и записываем в текстуру
    final_color = max(vec3f(0), min(vec3f(1), final_color));
    textureStore(output_texture, vec2<i32>(global_id.xy), vec4f(final_color, 1.));
}

// КОМПОЗИТИНГ С ДЕНОЙЗЕРОМ.
// Для каждого пикселя собираем соседей в радиусе 2, раскладываем их направления
// по 9 «корзинам» вокруг нормали и усредняем цвет с учётом направления и глубины.
@compute @workgroup_size(16, 16)
fn main_denoise(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let dimensions = textureDimensions(output_texture);
    if (global_id.x >= dimensions.x || global_id.y >= dimensions.y) { return; }

    let idx = global_id.y * dimensions.x + global_id.x;
    let center_compact = compact_buffer[idx];
    let center_data = center_buffer[idx];

    let center_color = vec3f(
        f32(center_data.color_and_pad.x),
        f32(center_data.color_and_pad.y),
        f32(center_data.color_and_pad.z)
    );

    // Если шума на этом пути не было (например, чистое зеркало или прямой свет), 
    // денойзинг только размоет идеальную картинку. Отдаем результат как есть.
    if (center_compact.light_and_noisy.w < 0.0) {
        let center_reflected = vec3f(
            f32(center_compact.light_and_noisy.x),
            f32(center_compact.light_and_noisy.y),
            f32(center_compact.light_and_noisy.z)
        );
        let final_color = ton_mapping(center_color * center_reflected);
        let clamped_color = max(vec3f(0.0), min(vec3f(1.0), final_color));
        textureStore(output_texture, vec2<i32>(global_id.xy), vec4f(clamped_color, 1.0));
        return;
    }

    let center_normal = normalize(vec3f(
        f32(center_data.normal_and_mat.x),
        f32(center_data.normal_and_mat.y),
        f32(center_data.normal_and_mat.z)
    ));
    let center_path_length = f32(center_compact.dir_and_length.w);

    // Локальный базис вокруг нормали для разложения направлений по корзинам
    let up = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(center_normal.x) > 0.9);
    let tangent = normalize(cross(up, center_normal));
    let bitangent = cross(center_normal, tangent);

    // 9 направлений: центр, 4 ближних и 4 диагональных луча
    const DIR_COUNT: i32 = 9;
    const k_inner: f32 = 0.515388; const k_outer: f32 = 1.425219;
    var bins_dir = array<vec3f, DIR_COUNT>(
        center_normal,                               
        normalize(center_normal + tangent * k_inner), 
        normalize(center_normal - tangent * k_inner), 
        normalize(center_normal + bitangent * k_inner), 
        normalize(center_normal - bitangent * k_inner), 
        normalize(center_normal + (tangent + bitangent) * k_outer), 
        normalize(center_normal + (-tangent + bitangent) * k_outer), 
        normalize(center_normal + (tangent - bitangent) * k_outer), 
        normalize(center_normal + (-tangent - bitangent) * k_outer) 
    );
    // x,y,z = накопленный цвет * вес, w = сумма весов
    var bins = array<vec4f, DIR_COUNT>(vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));

    const radius = 3;
    const radius_div = 1 / f32(radius * 4);
    for (var dy = -radius; dy <= radius; dy = dy + 1) {
        for (var dx = -radius; dx <= radius; dx = dx + 1) {
            let nx = i32(global_id.x) + dx;
            let ny = i32(global_id.y) + dy;

            // Проверка границ экрана
            if (nx < 0 || ny < 0 || nx >= i32(dimensions.x) || ny >= i32(dimensions.y)) {
                continue;
            }

            let n_idx = u32(ny) * dimensions.x + u32(nx);
            let neighbor_compact = compact_buffer[n_idx];
            let neighbor_path_length = f32(neighbor_compact.dir_and_length.w);

            let neighbor_dir = normalize(vec3f(
                f32(neighbor_compact.dir_and_length.x),
                f32(neighbor_compact.dir_and_length.y),
                f32(neighbor_compact.dir_and_length.z)
            ));
            let neighbor_reflected = vec3f(
                f32(neighbor_compact.light_and_noisy.x),
                f32(neighbor_compact.light_and_noisy.y),
                f32(neighbor_compact.light_and_noisy.z)
            );

            var max_dot = dot(neighbor_dir, bins_dir[0]);
            if (max_dot < 0.) { continue; }
            var bin_idx = 0;
            for (var i = 1; i < DIR_COUNT; i++) {
                let d = dot(neighbor_dir, bins_dir[i]);
                if (d > max_dot) {
                    max_dot = d;
                    bin_idx = i;
                }
            }

            // Вес соседа: гауссиана по экранному расстоянию и штраф за
            // отличие длины пути (сосед с другой глубиной почти не влияет).
            let diff = neighbor_path_length / center_path_length - 1;
            let dist_sq = f32(dx * dx + dy * dy);
            let w_spatial = exp(-dist_sq * radius_div) * max(0, 1 - diff * diff * 100);

            bins[bin_idx] += vec4f(neighbor_reflected, 1.0) * w_spatial;
        }
    }

    // Усредняем каждую корзину и взвешиваем по косинусу угла с нормалью
    var final_color = vec3f(0);
    for (var i = 0; i < DIR_COUNT; i++) {
        if (bins[i].w <= 0.001) { continue; }
        final_color += bins[i].rgb / bins[i].w * dot(center_normal, bins_dir[i]); 
    }

    // Применяем tonemapping и ограничиваем диапазон [0, 1]
    final_color = ton_mapping(final_color * (1.0 / f32(DIR_COUNT)) * center_color);
    final_color = max(vec3f(0.0), min(vec3f(1.0), final_color));

    textureStore(output_texture, vec2<i32>(global_id.xy), vec4f(final_color, 1.0));
}
