enable f16;

struct Uniform {
    // секунд с начала работы программы
    time: f32,
    // просто коэффициенты для вывода правильного uv
    aspect: vec2f,
    // вращение камеры
    camera_mat: mat3x3f,
    // матрица для вращения камеры
    camera_pos: vec3f,
    // чем больше значения тем больше зум
    camera_zoom: f32,
    // размер пикселя относительно uv, считать как 2 / min(колич. пикс. по высоте, колич. пикс. по ширине)
    pixel_size: f32,
    // свет фона
    background_color: vec3f,
    polygons_count: u32,
    bounces: u32,
    samples: u32,
    // graphics_mode: u32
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

struct NeighborDataCompact {
    light_and_noisy: vec4<f16>, // x: reflected_light.r, y: reflected_light.g, z: reflected_light.b, w: has_noisy
    dir_and_length: vec4<f16>,  // x: hit_dir.x, y: hit_dir.y, z: hit_dir.z, w: path_length
}
@binding(4) @group(0) var<storage, read_write> compact_buffer: array<NeighborDataCompact>;

struct CenterData {
    normal_and_mat: vec4<f16>,  // x: hit_normal.x, y: hit_normal.y, z: hit_normal.z, w: hit_mat_type
    color_and_pad: vec4<f16>,   // x: color.r, y: color.g, z: color.b, w: 0.0 (паддинг для кратности)
}
@binding(5) @group(0) var<storage, read_write> center_buffer: array<CenterData>;

// Выходная текстура нужна только для получения dimensions
@binding(3) @group(0) var output_texture: texture_storage_2d<rgba8unorm, write>;

// случайность
var<private> rng_state: u32;
fn hash_u32(seed: u32) -> u32 {
    let word = ((seed >> ((seed >> 28u) + 4u)) ^ seed) * 277803737u;
    return (word >> 22u) ^ word;
}
fn hash_f32(seed: u32) -> f32 { return f32(hash_u32(seed)) / 4294967295.0; }
fn new_seed(a: vec4<u32>) -> u32 {
    return hash_u32(hash_u32(hash_u32(hash_u32(a.x) + a.y) + a.z) + a.w);
}
fn new_seed_f32(a: vec4f) -> u32 {
    return new_seed(vec4<u32>(bitcast<u32>(a.x), bitcast<u32>(a.y), bitcast<u32>(a.z), bitcast<u32>(a.w)));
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
// обработка цвета
fn ton_mapping(x: vec3f) -> vec3f {
    return x * 1.2 / (x + vec3f(1.0));
}

// var<private> poly_intersect_count: i32 = 0;
fn poly_intersect(ro: vec3f, rd: vec3f, poly: Polygon, max_dist: f32) -> f32 {
    // poly_intersect_count++;
    // Предвычисляем разность для оптимизации
    let ro_offset = ro - poly.origin;
    // Трансформируем в локальное пространство треугольника
    let local_ro = poly.global_to_local * ro_offset;
    let local_rd = poly.global_to_local * rd;
    // Проверка параллельности плоскости треугольника
    if (abs(local_rd.z) < 0.00001) { return -1.0; }
    // Вычисляем расстояние до пересечения с плоскостью
    let t = -local_ro.z / local_rd.z;
    // EARLY EXIT: если пересечение за спиной или дальше текущего минимума
    if (t < 0.0 || t >= max_dist) { return -1.0; }
    // Вычисляем точку пересечения в локальных координатах
    let p = local_ro + local_rd * t;
    // Проверка барицентрических координат (оптимизированная)
    // Треугольник с вершинами (0,0,0), (1,0,0), (0,1,0)
    if (p.x >= 0.0 && p.y >= 0.0 && (p.x + p.y) <= 1.0) { return t; }
    return -1.0;
}
// var<private> box_intersect_count: i32 = 0;
fn box_intersect(
    box_min: vec3<f32>, box_max: vec3<f32>,
    ro_inv_dir: vec3<f32>, inv_dir: vec3<f32>
) -> f32 {
    // box_intersect_count++;
    // Использование FMA (Fused Multiply-Add) вместо (box_min - ro) * inv_dir
    // для максимальной скорости выполнения на GPU.
    let t0 = box_min * inv_dir + ro_inv_dir;
    let t1 = box_max * inv_dir + ro_inv_dir;
    let tmin_v = min(t0, t1);
    let tmax_v = max(t0, t1);
    let t_near = max(max(tmin_v.x, tmin_v.y), tmin_v.z);
    let t_far  = min(min(tmax_v.x, tmax_v.y), tmax_v.z);
    let hit = t_near <= t_far && t_far >= 0.0;
    
    // Branchless return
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
                    // ПЕРЕДАЕМ min_dist для early exit в poly_intersect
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

// Честное отражение с правильным распределением 
struct RayReflection {
    color: vec3f,
    is_terminal: bool,
    newRo: vec3f,
    newRd: vec3f,
};
fn reflect_ray(ro: vec3f, rd: vec3f, rayHit: RayHit) -> RayReflection {
    var hit_color = uf.background_color;
    var terminal = true;
    let hit_poly_idx = rayHit.hit_poly_idx;
    let dist = rayHit.dist;
    var newRo = ro;
    var newRd = rd;

    // Если луч задел какой-то полигон, обрабатываем его материал
    if (hit_poly_idx != -1) {
        let poly = polygons[hit_poly_idx];
        var t = poly.t;
        if (t < 0.) { // если t отрицательное то полигон виден только с одной стороны
            t = -t;
        }

        var normal = poly.normal;
        if (dot(rd, poly.normal) > 0.0) { normal = -poly.normal; }
        newRo = ro + rd * dist + normal * 0.0001;

        if (t == 2.0) {
            // Режим 2: Свечение
            hit_color = poly.color;
            terminal = true;
        }
        else if (t == 0.0 || (-0.001 < t && t < 0.05)) {
            // Режим 0: Идеальное зеркало
            hit_color = poly.color;
            newRd = reflect(rd, normal);
            terminal = false;
        }
        else if (t == 1.0  || (9.95 < t && t < 1.001)) {
            // Режим 1: Идеально матовая поверхность
            hit_color = poly.color;
            newRd = rand3d_cosine_hemisphere(normal);
            terminal = false;
        }
        else if (t > 0.0 && t < 1.0) {
            // Режим от 0 до 1: Частично матовый материал
            hit_color = poly.color;
            let diffuse = rand3d_cosine_hemisphere(normal);
            let specular = reflect(rd, normal);
            newRd = normalize(mix(specular, diffuse, poly.t));
            terminal = false;
        }
        else {
            // Некорректное значение t — возвращаем отладочный ярко-розовый цвет
            hit_color = vec3f(10.0, 0.0, 10.0);
            terminal = true;
        }
    }
    return RayReflection(hit_color, terminal, newRo, newRd);
}

// Умное отражение для матовых поверхностей
// ТОЛЬНО для первого матовой поверхности на пути луча
// НЕ должен гарантировать равномерность распределения, его мы достигаем с помощью денойзера
fn smart_reflect_ray(ro: vec3f, rd: vec3f, rayHit: RayHit) -> RayReflection {
    if (rayHit.hit_poly_idx > -1) {
        let poly = polygons[rayHit.hit_poly_idx];
        var t = poly.t;
        if (t < 0.) { // если t отрицательное то полигон виден только с одной стороны
            t = -t;
        }
        if (0.01 < t && t <= 1.001) {
            var newRd = rd;
            var normal = poly.normal;
            if (dot(rd, poly.normal) > 0.0) { normal = -poly.normal; }
            let newRo = ro + rd * rayHit.dist + normal * 0.0001;
            if (t == 1.0  || (9.95 < t && t < 1.001)) {
                // Режим 1: Идеально матовая поверхность

                // нужно придумать более интерестный способ генерировать направление
                // напимер можно силой направлять луч к испочнику света
                newRd = rand3d_cosine_hemisphere(normal);
            } else {
                let diffuse = rand3d_cosine_hemisphere(normal);
                let specular = reflect(rd, normal);
                newRd = normalize(mix(specular, diffuse, poly.t)); // и тут что-то придумать
            }
            return RayReflection(poly.color, false, newRo, newRd);
        }
    }
    return reflect_ray(ro, rd, rayHit);
}

struct TraceData {
    color: vec3f,
    has_noisy: f32,
    reflected_light: vec3f,
    hit_mat_type: f32,
    hit_normal: vec3f,
    hit_dir: vec3f,
    path_length: f32,
}

// Трассировка с разделением пути
fn trace_ray_split(ro_in: vec3f, rd_in: vec3f) -> TraceData {
    var data: TraceData;
    data.color = vec3f(0.0);
    data.reflected_light = vec3f(1.0);
    data.has_noisy = -1.0;
    data.hit_mat_type = 0.0;
    data.hit_normal = vec3f(0.0);
    data.hit_dir = vec3f(0.0);
    data.path_length = 0.0;

    var throughput = vec3f(1.0);
    var ro = ro_in;
    var rd = rd_in;
    var found_noisy = false;
    var remaining_throughput = vec3f(1.0);

    for (var i = uf.bounces; i > 0; i--) {
        let hit = cast_ray(ro, rd);

        if (!found_noisy) {
            // let refl = reflect_ray(ro, rd, hit);
            data.path_length += hit.dist;

            let hit_poly_idx = hit.hit_poly_idx;
            var is_noisy = false;
            
            if (hit_poly_idx != -1) {
                let t = abs(polygons[hit_poly_idx].t);
                // Шумящие поверхности: 0 < t < 2 (т.е. матовые и глосси)
                if (t > 0.0 && t < 2.0) {
                    is_noisy = true;
                }
            }

            if (is_noisy) {
                // Встретили первую шумящую поверхность
                let refl = smart_reflect_ray(ro, rd, hit);

                found_noisy = true;
                data.has_noisy = 1.0;
                data.color = throughput * refl.color;
                
                let poly = polygons[hit_poly_idx];
                data.hit_normal = poly.normal;
                if (dot(rd, poly.normal) > 0.0) { data.hit_normal = -poly.normal; }
                data.hit_dir = refl.newRd;
                data.hit_mat_type = poly.t;

                remaining_throughput = vec3f(1.0);
                if (refl.is_terminal) {
                    data.reflected_light = remaining_throughput;
                    break;
                }
                ro = refl.newRo;
                rd = refl.newRd;
            } else {
                // Не шумящая поверхность (зеркало, свет или фон)
                let refl = reflect_ray(ro, rd, hit);
                
                throughput *= refl.color;
                if (refl.is_terminal) {
                    data.color = throughput;
                    break;
                } else if (i == 1) {
                    data.color = vec3f(0.0);
                    break;
                }
                ro = refl.newRo;
                rd = refl.newRd;
            }
        } else {
            let refl = reflect_ray(ro, rd, hit);
            // Уже нашли шумящую, копим остаток пути
            remaining_throughput *= refl.color;
            if (refl.is_terminal) {
                data.reflected_light = remaining_throughput;
                break;
            } else if (i == 1) {
                data.reflected_light = vec3f(0.0);
                break;
            }
            ro = refl.newRo;
            rd = refl.newRd;
        }
    }
    return data;
}

// --- ШЕЙДЕР 1: СБОР ДАННЫХ (1 СЭМПЛ) ---
@compute @workgroup_size(16, 16)
fn main_pass1(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let dimensions = textureDimensions(output_texture);
    if (global_id.x >= dimensions.x || global_id.y >= dimensions.y) { return; }
    
    let uv = (vec2<f32>(global_id.xy) / vec2<f32>(dimensions) - 0.5) * uf.aspect;
    rng_state = new_seed(vec4u(bitcast<u32>(uf.time), global_id.x, global_id.y, 0));

    let ro = uf.camera_pos;
    let rd = normalize(uf.camera_mat * vec3f(uv + uf.pixel_size * vec2f(random_f32(), random_f32()), uf.camera_zoom));

    let data = trace_ray_split(ro, rd);
    let idx = global_id.y * dimensions.x + global_id.x;
    
    compact_buffer[idx] = NeighborDataCompact(
        vec4<f16>(f16(data.reflected_light.r), f16(data.reflected_light.g), f16(data.reflected_light.b), f16(data.has_noisy)),
        vec4<f16>(f16(data.hit_dir.x), f16(data.hit_dir.y), f16(data.hit_dir.z), f16(data.path_length))
    );

    center_buffer[idx] = CenterData(
        vec4<f16>(f16(data.hit_normal.x), f16(data.hit_normal.y), f16(data.hit_normal.z), f16(data.hit_mat_type)),
        vec4<f16>(f16(data.color.r), f16(data.color.g), f16(data.color.b), f16(0.0))
    );
}
