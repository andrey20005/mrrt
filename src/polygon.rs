use glam::{Mat3, Vec3};
use crate::shaders::path_splitter as gpu; // Сгенерированная wgsl_to_wgpu структура Polygon

/// Тяжелая CPU-структура полигона для логики, парсинга и построения BVH
#[derive(Debug, Clone)]
pub struct Polygon {
    // Входные базовые данные
    pub v1: Vec3,
    pub v2: Vec3,
    pub v3: Vec3,
    pub color: Vec3,
    pub t: f32,

    // Вычисляемые на CPU данные (зависят от координат вершин)
    pub normal: Vec3,
    pub min: Vec3,
    pub max: Vec3,
    pub global_to_local: Mat3,
}

impl Polygon {
    /// Конструктор принимает только базовые данные, а остальное считает сам
    pub fn new(v1: Vec3, v2: Vec3, v3: Vec3, color: Vec3, t: f32) -> Self {
        let mut poly = Self {
            v1,
            v2,
            v3,
            color,
            t,
            // Инициализируем временными дефолтными значениями перед вызовом update
            normal: Vec3::ZERO,
            min: Vec3::ZERO,
            max: Vec3::ZERO,
            global_to_local: Mat3::IDENTITY,
        };

        // Принудительно запускаем пересчет зависимых полей
        poly.update();
        poly
    }

    /// Пересчитывает нормаль, границы AABB и матрицу трансформации на основе текущих координат вершин
    pub fn update(&mut self) {
        // 1. Вычисляем ребра треугольника
        let edge1 = self.v2 - self.v1;
        let edge2 = self.v3 - self.v1;

        // 2. Считаем и нормализуем нормаль
        self.normal = edge1.cross(edge2).normalize_or_zero() * -1.0;

        // 3. Считаем ограничивающий контейнер (AABB) для BVH
        self.min = self.v1.min(self.v2).min(self.v3);
        self.max = self.v1.max(self.v2).max(self.v3);

        // 4. Строим матрицу перехода global_to_local.
        // Нам нужен базис, где edge1 и edge2 станут осями X и Y локального пространства, 
        // а нормаль — осью Z.
        let local_to_global = Mat3::from_cols(edge1, edge2, self.normal);
        
        // Инвертируем её, чтобы получить матрицу перехода ИЗ глобальных В локальные координаты
        // Если треугольник вырожденный (вершины на одной линии), обратная матрица вернет IDENTITY
        self.global_to_local = local_to_global.inverse();
    }

    /// Конвертирует тяжелый CPU-полигон в компактный GPU-вариант для storage-буфера
    pub fn to_gpu(&self) -> gpu::Polygon {
        gpu::Polygon {
            global_to_local: self.global_to_local,
            normal: self.normal,
            origin: self.v1, // Первая вершина треугольника — точка отсчета локального пространства
            color: self.color,
            t: self.t,
        }
    }
}

/// Вспомогательные операции над срезами полигонов для расстановки моделей на сцене.
pub trait PolygonSliceExt {
    /// Сдвигает все полигоны в срезе на вектор смещения
    fn translate(&mut self, offset: Vec3);
    /// Поворачивает/масштабирует все полигоны в срезе матрицей 3x3
    fn transform(&mut self, matrix: Mat3);
}

// Реализуем этот трейт для любого изменяемого среза полигонов
impl PolygonSliceExt for [Polygon] {
    fn translate(&mut self, offset: Vec3) {
        for poly in self.iter_mut() {
            poly.v1 += offset;
            poly.v2 += offset;
            poly.v3 += offset;
            
            // Обязательный вызов пересчета зависимых полей
            poly.update();
        }
    }

    fn transform(&mut self, matrix: Mat3) {
        for poly in self.iter_mut() {
            // Применяем линейное преобразование к каждой вершине треугольника
            poly.v1 = matrix * poly.v1;
            poly.v2 = matrix * poly.v2;
            poly.v3 = matrix * poly.v3;
            
            // Обязательный вызов пересчета зависимых полей
            poly.update();
        }
    }
}
