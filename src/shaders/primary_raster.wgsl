// Растеризация первого попадания камерного луча в G-buffer.
// Дальнейшие отскоки по-прежнему трассируются через BVH в path_splitter.
enable f16;

struct Uniform {
    // время с начала работы программы (используется как seed для RNG)
    time: f32,
    // коэффициенты для перевода экранных координат в корректный uv
    aspect: vec2f,
    // матрица вращения камеры
    camera_mat: mat3x3f,
    // позиция камеры в мире
    camera_pos: vec3f,
    // чем больше значение, тем больше зум
    camera_zoom: f32,
    // размер пикселя относительно uv: 2 / min(ширина, высота)
    pixel_size: f32,
    // цвет фона (свет окружения)
    background_color: vec3f,
    // максимальное число отскоков луча
    bounces: u32,
}
@binding(0) @group(0) var<uniform> uf: Uniform;

struct Polygon {
    global_to_local: mat3x3f,
    normal: vec3f,
    origin: vec3f,
    color: vec3f,
    t: f32,
}
@binding(1) @group(0) var<storage, read> polygons: array<Polygon>;

// Ближняя и дальняя плоскости для перевода глубины в диапазон [0, 1].
const NEAR: f32 = 0.01;
const FAR: f32 = 1000.0;

struct VertexOutput {
    @builtin(position) clip_pos: vec4f,
    @location(0) world_pos: vec3f,
    @location(1) @interpolate(flat) poly_idx: u32,
}

@vertex
fn vertex_main(
    @location(0) position: vec3f,
    @builtin(vertex_index) vertex_index: u32,
) -> VertexOutput {
    // Каждый полигон — три последовательные вершины, поэтому номер полигона
    // равен номеру тройки вершин.
    let poly_idx = vertex_index / 3u;

    // Переводим точку в пространство камеры (camera_mat ортогональна).
    let rel = position - uf.camera_pos;
    let p_cam = vec3f(
        dot(uf.camera_mat[0], rel),
        dot(uf.camera_mat[1], rel),
        dot(uf.camera_mat[2], rel),
    );

    // Проекция повторяет формулу камерного луча из path_splitter:
    // uv = (pixel / size - 0.5) * aspect, луч = (uv, camera_zoom).
    // По Y знак инвертирован: в path_splitter строка 0 — это низ изображения,
    // а в NDC растеризатора +Y — это верх (строка 0).
    let ndc_x = 2.0 * uf.camera_zoom * p_cam.x / (uf.aspect.x * p_cam.z);
    let ndc_y = -2.0 * uf.camera_zoom * p_cam.y / (uf.aspect.y * p_cam.z);
    let ndc_z = (FAR / (FAR - NEAR)) * p_cam.z - (FAR * NEAR / (FAR - NEAR));

    return VertexOutput(
        vec4f(ndc_x * p_cam.z, ndc_y * p_cam.z, ndc_z, p_cam.z),
        position,
        poly_idx,
    );
}

struct FragmentOutput {
    @location(0) position_and_distance: vec4f,
    @location(1) poly_id: u32,
}

@fragment
fn fragment_main(in: VertexOutput) -> FragmentOutput {
    let poly = polygons[in.poly_idx];
    let ray_dir = normalize(in.world_pos - uf.camera_pos);

    // Односторонние полигоны (t < 0) видны только с лицевой стороны —
    // так же, как в cast_ray в path_splitter.
    if (poly.t < 0.0 && dot(ray_dir, poly.normal) >= 0.0) {
        discard;
    }

    let distance = length(in.world_pos - uf.camera_pos);
    return FragmentOutput(
        vec4f(in.world_pos, distance),
        in.poly_idx + 1u,
    );
}
