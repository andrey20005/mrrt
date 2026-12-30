use winit::event_loop::{ControlFlow, EventLoop};

pub mod app_prelude;
pub mod bvh;
pub mod camera;
pub mod fps_counter;
pub mod obj_parser;
pub mod polygon;
pub mod ray_app;
pub mod shaders;
pub mod texture_mapping;

fn main() {
    // wgpu использует `log` для логирования, поэтому инициализируем `env_logger`.
    // Уровень логирования задается переменной окружения `RUST_LOG`.
    env_logger::init();

    let event_loop = EventLoop::new().unwrap();

    // Рендерим максимально быстро: новая итерация цикла начинается сразу
    // после завершения предыдущей, без ожидания новых событий.
    event_loop.set_control_flow(ControlFlow::Poll);

    // Основная логика приложения — трассировка пути на GPU.
    let mut app = app_prelude::App::<ray_app::RayApp>::new();
    event_loop.run_app(&mut app).unwrap();
}
