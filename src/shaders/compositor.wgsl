// Простая сборка финального изображения без денойзера.
enable f16;

// 8 байт на пиксель: отражённый свет и флаг шума.
struct LightData {
    light_and_noisy: vec4<f16>, // xyz: reflected_light, w: has_noisy
}
@binding(6) @group(0) var<storage, read> light_buffer: array<LightData>;

// Ровно 16 байт на пиксель.
struct CenterData {
    normal_and_mat: vec4<f16>,  // xyz: hit_normal, w: hit_mat_type
    // xyz: color, w: расстояние до освещаемой точки (здесь не используется).
    color_and_pad: vec4<f16>,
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
    let center_light = light_buffer[idx];
    let center_data = center_buffer[idx];

    let center_color = vec3f(
        f32(center_data.color_and_pad.x),
        f32(center_data.color_and_pad.y),
        f32(center_data.color_and_pad.z)
    );
    let center_reflected = vec3f(
        f32(center_light.light_and_noisy.x),
        f32(center_light.light_and_noisy.y),
        f32(center_light.light_and_noisy.z)
    );

    // Базовая сборка цвета
    var final_color = center_color * center_reflected;

    // Применяем tonemapping
    final_color = ton_mapping(final_color);

    // Ограничиваем диапазон и записываем в текстуру
    final_color = max(vec3f(0), min(vec3f(1), final_color));
    textureStore(output_texture, vec2<i32>(global_id.xy), vec4f(final_color, 1.));
}
