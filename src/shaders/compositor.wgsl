// Финальная сборка кадра в полном разрешении: умножение света на альбедо,
// tonemapping и растягивание низкоразрешённого освещения на весь экран.
enable f16;

// 8 байт на пиксель: направление луча и знаковая длина пути.
struct DirData {
    dir_and_length: vec4<f16>, // w < 0 — чистый пиксель, w == 0 — шумный
}
@binding(4) @group(0) var<storage, read> dir_buffer: array<DirData>;

// 8 байт на пиксель: отражённый свет (нужен только для чистых пикселей).
struct LightData {
    light_and_noisy: vec4<f16>, // xyz: reflected_light, w: статус
}
@binding(6) @group(0) var<storage, read> light_buffer: array<LightData>;

// Ровно 16 байт на пиксель.
struct CenterData {
    normal_and_mat: vec4<f16>,  // xyz: hit_normal, w: hit_mat_type
    // xyz: color, w: расстояние до освещаемой точки (здесь не используется).
    color_and_pad: vec4<f16>,
}
@binding(5) @group(0) var<storage, read> center_buffer: array<CenterData>;

// Освещение низкого разрешения: заполняет либо lighting (без денойзера),
// либо Pass 3 (после денойзера).
@binding(2) @group(0) var lowres_light: texture_2d<f32>;
@binding(7) @group(0) var lowres_sampler: sampler;

@binding(3) @group(0) var output_texture: texture_storage_2d<rgba8unorm, write>;

// Простой tonemapping, переводящий HDR-цвет в [0, 1].
fn ton_mapping(x: vec3f) -> vec3f {
    return x * 1.2 / (x + vec3f(1.0));
}

@compute @workgroup_size(16, 16)
fn main_pass2(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let dimensions = textureDimensions(output_texture);
    if (global_id.x >= dimensions.x || global_id.y >= dimensions.y) { return; }

    let idx = global_id.y * dimensions.x + global_id.x;
    let signed_length = f32(dir_buffer[idx].dir_and_length.w);

    var reflected: vec3f;
    if (signed_length < 0.0) {
        // Чистый пиксель (зеркало, свет, фон) — готовый свет полного разрешения.
        let light = light_buffer[idx].light_and_noisy;
        reflected = vec3f(f32(light.x), f32(light.y), f32(light.z));
    } else {
        // Шумный пиксель — билинейно берём освещение низкого разрешения.
        let uv = (vec2<f32>(global_id.xy) + vec2<f32>(0.5)) / vec2<f32>(dimensions);
        reflected = textureSampleLevel(lowres_light, lowres_sampler, uv, 0.0).rgb;
    }

    let center_data = center_buffer[idx];
    let center_color = vec3f(
        f32(center_data.color_and_pad.x),
        f32(center_data.color_and_pad.y),
        f32(center_data.color_and_pad.z)
    );

    var final_color = ton_mapping(center_color * reflected);
    final_color = max(vec3f(0.0), min(vec3f(1.0), final_color));
    textureStore(output_texture, vec2<i32>(global_id.xy), vec4f(final_color, 1.0));
}
