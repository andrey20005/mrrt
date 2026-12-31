// Второй шейдер расчёта освещения. Работает на сетке низкого разрешения:
// для каждой ячейки выбирает один шумный пиксель полного разрешения,
// считает для него свет и складывает результат в уменьшенные буферы.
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
    // размер виртуального экрана полного разрешения
    screen_width: u32,
    screen_height: u32,
    // размер сетки низкого разрешения для освещения и денойзера
    low_width: u32,
    low_height: u32,
}
@binding(0) @group(0) var<uniform> uf: Uniform;

struct Polygon {
    // переводит в пространство где координаты вершин (0 0 0) (1 0 0) (0 1 0)
    global_to_local: mat3x3f,
    // направление не вожно
    normal: vec3f,
    // центр основной вершины
    origin: vec3f,
    // в зависимости от контекста
    color: vec3f,
    // от 0 до 1 это частично матовая поверхность
    //   где 0 зеркало, 0.5 полу матовый материал, а 1 идеально матовый
    //   в этих случаях color это степень поглащения материала
    // 2 это материал без переотражений, свечение
    //   в таком случае color это яркость свечения
    t: f32
}
// просто список полигонов на сцене
@binding(1) @group(0) var<storage, read> polygons: array<Polygon>;

struct BvhNode {
    box_max: vec3f,
    // первый ребенок всегда находтся на +1
    // номер второго ребенка или номер начала полигонов
    sec_child_or_first_poly: i32,
    box_min: vec3f,
    // если отрицательное число то в коробке лежат две другие коробки, иначе полигоны в количестве
    poly_count: i32
}
@binding(2) @group(0) var<storage, read> bvh: array<BvhNode>;

// 8 байт на пиксель: направление луча и длина пути.
// Статус пикселя кодируется значением w:
//   > 0  — шумный трассированный путь, w = длина пути;
//   < 0  — чистый трассированный путь (зеркало, свет, фон), w = -длина пути;
//   == 0 — освещение ещё не считалось (ожидает второй шейдер), направления нет.
struct DirData {
    dir_and_length: vec4<f16>,
}
@binding(4) @group(0) var<storage, read_write> dir_buffer: array<DirData>;

struct CenterData {
    normal_and_mat: vec4<f16>,  // xyz: hit_normal, w: hit_mat_type
    // xyz: color, w: расстояние от камеры до освещаемой точки.
    color_and_pad: vec4<f16>,
}
@binding(5) @group(0) var<storage, read> center_buffer: array<CenterData>;

// 8 байт на пиксель: отражённый свет и флаг шума.
struct LightData {
    // xyz: reflected_light,
    // w: has_noisy (1 — шумный путь, -1 — чистый, 0 — ожидает второй шейдер).
    light_and_noisy: vec4<f16>,
}
@binding(6) @group(0) var<storage, read_write> light_buffer: array<LightData>;

struct SpecData {
    spec_dir: vec4<f16>, // xyz: mirror reflection dir, w: 0.0
}
@binding(7) @group(0) var<storage, read> spec_buffer: array<SpecData>;

struct SurfaceData {
    // xyz: начало вторичного луча (точка + смещение от поверхности),
    // w: сколько отскоков осталось после первой шумной поверхности.
    origin_and_bounces: vec4<f32>,
}
@binding(9) @group(0) var<storage, read> surface_buffer: array<SurfaceData>;


// Уменьшенный пиксель: все данные, нужные денойзеру и компоновке.
// 40 байт на пиксель: dir, light, normal/mat, color/depth, spec.
struct LowPixel {
    dir_and_length: vec4<f16>,
    light_and_noisy: vec4<f16>,
    normal_and_mat: vec4<f16>,
    color_and_depth: vec4<f16>,
    spec_dir: vec4<f16>,
}
// Уменьшенный буфер: в него lighting пишет результат, а денойзер его читает.
@binding(8) @group(0) var<storage, read_write> low_buffer: array<LowPixel>;

// HDR-текстура низкого разрешения: сырой свет (если денойзер выключен)
// или свет после денойзера (его перезапишет Pass 3).
@binding(3) @group(0) var lowres_light: texture_storage_2d<rgba16float, write>;

// --- ГЕНЕРАТОР СЛУЧАЙНЫХ ЧИСЕЛ (PCG-подобный хэш) ---
var<private> rng_state: u32;
fn hash_u32(seed: u32) -> u32 {
    let word = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
    return (word >> 22u) ^ word;
}
fn new_seed(a: vec4<u32>) -> u32 {
    return hash_u32(hash_u32(hash_u32(hash_u32(a.x) + a.y) + a.z) + a.w);
}
fn random_u32() -> u32 {
    let old_state = rng_state;
    rng_state = old_state * 747796405u + 2891336453u;
    return hash_u32(rng_state);
}
fn random_f32() -> f32 { return f32(random_u32()) / 4294967295.0; }
fn rand3d_cosine_hemisphere(n: vec3f) -> vec3f {
    let r_sq = random_f32();
    let r = sqrt(r_sq);
    let phi = random_f32() * 6.283185307;
    let local_dir = vec3f(r * cos(phi), r * sin(phi), sqrt(max(0.0, 1.0 - r_sq)));
    let up = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 1.0, 0.0), abs(n.x) > 0.9);
    let tangent = normalize(cross(up, n));
    let bitangent = cross(n, tangent);
    return tangent * local_dir.x + bitangent * local_dir.y + n * local_dir.z;
}

// --- ЛОГИКА РЕЙТРЕЙСИНГА ---

fn poly_intersect(ro: vec3f, rd: vec3f, poly: Polygon, max_dist: f32) -> f32 {
    let ro_offset = ro - poly.origin;
    let local_ro = poly.global_to_local * ro_offset;
    let local_rd = poly.global_to_local * rd;
    if (abs(local_rd.z) < 0.00001) { return -1.0; }
    let t = -local_ro.z / local_rd.z;
    if (t < 0.0 || t >= max_dist) { return -1.0; }
    let p = local_ro + local_rd * t;
    if (p.x >= 0.0 && p.y >= 0.0 && (p.x + p.y) <= 1.0) { return t; }
    return -1.0;
}

fn box_intersect(
    box_min: vec3<f32>, box_max: vec3<f32>,
    ro_inv_dir: vec3<f32>, inv_dir: vec3<f32>
) -> f32 {
    let t0 = box_min * inv_dir + ro_inv_dir;
    let t1 = box_max * inv_dir + ro_inv_dir;
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let t_near = max(max(tmin_v.x, tmin_v.y), tmin_v.z);
    let t_far  = min(min(tmax_v.x, tmax_v.y), tmax_v.z);
    let hit = t_near <= t_far && t_far >= 0.0;
    return select(-1.0, max(0.0, t_near), hit);
}

fn get_inv_dir(rd: vec3<f32>) -> vec3<f32> {
    let eps = 1e-5;
    let sx = select(rd.x, eps, abs(rd.x) < eps);
    let sy = select(rd.y, eps, abs(rd.y) < eps);
    let sz = select(rd.z, eps, abs(rd.z) < eps);
    return vec3<f32>(1.0 / sx, 1.0 / sy, 1.0 / sz);
}

struct RayHit {
    hit_poly_idx: i32,
    dist: f32,
}
fn cast_ray(ro: vec3f, rd: vec3f) -> RayHit {
    var min_dist = 1000000.0;
    var hit_poly_idx: i32 = -1;

    let inv_dir = get_inv_dir(rd);
    let ro_inv_dir = -ro * inv_dir;

    var stack: array<i32, 32>;
    stack[0] = 0;
    var stack_ptr: i32 = 0;

    while (stack_ptr >= 0) {
        let currentNodeIdx = stack[stack_ptr];
        stack_ptr = stack_ptr - 1;

        let node = bvh[currentNodeIdx];
        let box_dist = box_intersect(node.box_min, node.box_max, ro_inv_dir, inv_dir);

        if (box_dist < 0.0 || box_dist >= min_dist) {
            continue;
        }

        if (node.poly_count > 0) {
            let startPoly = node.sec_child_or_first_poly;
            let endPoly = startPoly + node.poly_count;

            for (var i: i32 = startPoly; i < endPoly; i = i + 1) {
                let polygon = polygons[i];
                if (polygon.t >= 0.0 || dot(rd, polygon.normal) < 0.0) {
                    let dist = poly_intersect(ro, rd, polygon, min_dist);
                    if (dist > 0.0 && dist < min_dist) {
                        min_dist = dist;
                        hit_poly_idx = i;
                    }
                }
            }
        } else {
            let child1_idx = currentNodeIdx + 1;
            let child2_idx = node.sec_child_or_first_poly;

            let child1 = bvh[child1_idx];
            let child2 = bvh[child2_idx];

            let ch1_dist = box_intersect(child1.box_min, child1.box_max, ro_inv_dir, inv_dir);
            let ch2_dist = box_intersect(child2.box_min, child2.box_max, ro_inv_dir, inv_dir);

            let c1_hit = ch1_dist >= 0.0 && ch1_dist < min_dist;
            let c2_hit = ch2_dist >= 0.0 && ch2_dist < min_dist;

            if (c1_hit && c2_hit) {
                stack_ptr = min(stack_ptr + 2, 31);
                if (ch1_dist < ch2_dist) {
                    stack[stack_ptr - 1] = child2_idx;
                    stack[stack_ptr] = child1_idx;
                } else {
                    stack[stack_ptr - 1] = child1_idx;
                    stack[stack_ptr] = child2_idx;
                }
            } else if (c1_hit) {
                stack_ptr = min(stack_ptr + 1, 31);
                stack[stack_ptr] = child1_idx;
            } else if (c2_hit) {
                stack_ptr = min(stack_ptr + 1, 31);
                stack[stack_ptr] = child2_idx;
            }
        }
    }

    return RayHit(hit_poly_idx, min_dist);
}

struct RayReflection {
    color: vec3f,
    is_terminal: bool,
    newRo: vec3f,
    newRd: vec3f,
}
fn reflect_ray(ro: vec3f, rd: vec3f, rayHit: RayHit) -> RayReflection {
    var hit_color = uf.background_color;
    var terminal = true;
    let hit_poly_idx = rayHit.hit_poly_idx;
    let dist = rayHit.dist;
    var newRo = ro;
    var newRd = rd;

    if (hit_poly_idx != -1) {
        let poly = polygons[hit_poly_idx];
        var t = poly.t;
        if (t < 0.) {
            t = -t;
        }

        var normal = poly.normal;
        if (dot(rd, poly.normal) > 0.0) { normal = -poly.normal; }
        newRo = ro + rd * dist + normal * 0.0001;

        if (t == 2.0) {
            hit_color = poly.color;
            terminal = true;
        } else if (t == 0.0 || (-0.001 < t && t < 0.05)) {
            hit_color = poly.color;
            newRd = reflect(rd, normal);
            terminal = false;
        } else if (t == 1.0) {
            hit_color = poly.color;
            newRd = rand3d_cosine_hemisphere(normal);
            terminal = false;
        } else if (t > 0.0 && t < 1.0) {
            hit_color = poly.color;
            let diffuse = rand3d_cosine_hemisphere(normal);
            let specular = reflect(rd, normal);
            newRd = normalize(mix(specular, diffuse, poly.t));
            terminal = false;
        } else {
            hit_color = vec3f(10.0, 0.0, 10.0);
            terminal = true;
        }
    }
    return RayReflection(hit_color, terminal, newRo, newRd);
}

// Псевдослучайный выбор внутри ячейки: недорогой хэш по координатам ячейки.
fn cell_hash(cell: vec2<u32>) -> u32 {
    var v = cell.x * 1664525u + cell.y * 1013904223u + 374761393u;
    v = (v ^ (v >> 16u)) * 2246822519u;
    v = (v ^ (v >> 13u)) * 3266489917u;
    return v ^ (v >> 16u);
}

@compute @workgroup_size(16, 16)
fn main_lighting(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let low = vec2<u32>(uf.low_width, uf.low_height);
    if (global_id.x >= low.x || global_id.y >= low.y) { return; }

    let full = vec2<u32>(uf.screen_width, uf.screen_height);
    let low_idx = global_id.y * low.x + global_id.x;

    // Прямоугольник пикселей полного разрешения, который покрывает эта ячейка.
    let x0 = (global_id.x * full.x) / low.x;
    let x1 = max(x0 + 1u, ((global_id.x + 1u) * full.x) / low.x);
    let y0 = (global_id.y * full.y) / low.y;
    let y1 = max(y0 + 1u, ((global_id.y + 1u) * full.y) / low.y);

    // Считаем шумные пиксели в ячейке (dir.w == 0).
    var noisy_count = 0u;
    for (var y = y0; y < y1; y = y + 1u) {
        let row = y * full.x;
        for (var x = x0; x < x1; x = x + 1u) {
            if (f32(dir_buffer[row + x].dir_and_length.w) == 0.0) {
                noisy_count = noisy_count + 1u;
            }
        }
    }

    var src_pixel: vec2<u32>;
    if (noisy_count > 0u) {
        // Берём случайный шумный пиксель ячейки.
        let pick = cell_hash(global_id.xy) % noisy_count;
        var seen = 0u;
        src_pixel = vec2<u32>(x0, y0);
        for (var y = y0; y < y1; y = y + 1u) {
            let row = y * full.x;
            for (var x = x0; x < x1; x = x + 1u) {
                if (f32(dir_buffer[row + x].dir_and_length.w) == 0.0) {
                    if (seen == pick) {
                        src_pixel = vec2<u32>(x, y);
                    }
                    seen = seen + 1u;
                }
            }
        }
    } else {
        // Шумных пикселей нет — ячейка чистая, берём пиксель из её центра.
        src_pixel = vec2<u32>((x0 + x1) / 2u, (y0 + y1) / 2u);
    }

    let idx = src_pixel.y * full.x + src_pixel.x;
    let center_data = center_buffer[idx];
    let spec_data = spec_buffer[idx];

    var pixel: LowPixel;
    pixel.normal_and_mat = center_data.normal_and_mat;
    pixel.color_and_depth = center_data.color_and_pad;
    pixel.spec_dir = spec_data.spec_dir;

    // Чистая ячейка: свет уже готов после path_splitter, копируем как есть.
    if (noisy_count == 0u) {
        let clean_dir = dir_buffer[idx];
        let clean_light = light_buffer[idx];
        pixel.dir_and_length = clean_dir.dir_and_length;
        pixel.light_and_noisy = clean_light.light_and_noisy;
        low_buffer[low_idx] = pixel;
        let light_rgb = vec3f(
            f32(clean_light.light_and_noisy.x),
            f32(clean_light.light_and_noisy.y),
            f32(clean_light.light_and_noisy.z)
        );
        textureStore(lowres_light, vec2<i32>(global_id.xy), vec4f(light_rgb, 1.0));
        return;
    }

    // Тот же seed по экранным координатам выбранного пикселя.
    rng_state = new_seed(vec4u(bitcast<u32>(uf.time * 0), src_pixel.x, src_pixel.y, 0));

    let center_normal = normalize(vec3f(
        f32(center_data.normal_and_mat.x),
        f32(center_data.normal_and_mat.y),
        f32(center_data.normal_and_mat.z)
    ));
    let mat_t = abs(f32(center_data.normal_and_mat.w));

    let spec_vec = vec3f(f32(spec_data.spec_dir.x), f32(spec_data.spec_dir.y), f32(spec_data.spec_dir.z));
    let spec_dir = spec_vec / max(length(spec_vec), 0.0001);

    // Первое шумное направление после матовой/глянцевой поверхности.
    var hit_dir: vec3f;
    if (0.01 < mat_t && mat_t <= 1.001) {
        if (mat_t == 1.0) {
            hit_dir = rand3d_cosine_hemisphere(center_normal);
        } else {
            let diffuse = rand3d_cosine_hemisphere(center_normal);
            hit_dir = normalize(mix(spec_dir, diffuse, mat_t));
        }
    } else {
        hit_dir = spec_dir;
    }

    let surface = surface_buffer[idx].origin_and_bounces;
    var ro = surface.xyz;
    var rd = hit_dir;
    var reflected_light = vec3f(1.0);
    var remaining_throughput = vec3f(1.0);
    let remaining_bounces = i32(surface.w);

    // Остаток пути после первой шумной поверхности.
    for (var b = remaining_bounces; b > 0; b = b - 1) {
        let hit = cast_ray(ro, rd);
        let refl = reflect_ray(ro, rd, hit);
        remaining_throughput *= refl.color;
        if (refl.is_terminal) {
            reflected_light = remaining_throughput;
            break;
        } else if (b == 1) {
            reflected_light = vec3f(0.0);
            break;
        }
        ro = refl.newRo;
        rd = refl.newRd;
    }

    let path_length = max(f32(center_data.color_and_pad.w), 0.0001);
    pixel.dir_and_length = vec4<f16>(f16(hit_dir.x), f16(hit_dir.y), f16(hit_dir.z), f16(path_length));
    pixel.light_and_noisy = vec4<f16>(f16(reflected_light.r), f16(reflected_light.g), f16(reflected_light.b), f16(1.0));
    low_buffer[low_idx] = pixel;
    textureStore(lowres_light, vec2<i32>(global_id.xy), vec4f(reflected_light, 1.0));
}
