use anyhow::{Context, Result, ensure};
use ash::vk;
use serde_json::{Value, json};
use std::{process::ExitCode, sync::Mutex, time::Instant};

struct Warnings(Mutex<Vec<String>>);
static WARNINGS: Warnings = Warnings(Mutex::new(Vec::new()));

impl log::Log for Warnings {
	fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
		metadata.level() <= log::Level::Warn
	}

	fn log(&self, record: &log::Record<'_>) {
		if self.enabled(record.metadata()) {
			self.0.lock().unwrap().push(record.args().to_string());
		}
	}

	fn flush(&self) {}
}

fn draw_frame(device: &wgpu::Device, queue: &wgpu::Queue) -> Result<()> {
	let size = wgpu::Extent3d { width: 1280, height: 720, depth_or_array_layers: 1 };
	let row = size.width * 4;
	let texture = device.create_texture(&wgpu::TextureDescriptor {
		label: None,
		size,
		mip_level_count: 1,
		sample_count: 1,
		dimension: wgpu::TextureDimension::D2,
		format: wgpu::TextureFormat::Rgba8Unorm,
		usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
		view_formats: &[],
	});
	let buffer = device.create_buffer(&wgpu::BufferDescriptor {
		label: None,
		size: u64::from(row * size.height),
		usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
		mapped_at_creation: false,
	});
	let view = texture.create_view(&Default::default());
	let mut encoder = device.create_command_encoder(&Default::default());
	{
		let _pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
			color_attachments: &[Some(wgpu::RenderPassColorAttachment {
				view: &view,
				depth_slice: None,
				resolve_target: None,
				ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::GREEN), store: wgpu::StoreOp::Store },
			})],
			..Default::default()
		});
	}
	let layout = wgpu::TexelCopyBufferLayout { bytes_per_row: Some(row), ..Default::default() };
	encoder.copy_texture_to_buffer(texture.as_image_copy(), wgpu::TexelCopyBufferInfo { buffer: &buffer, layout }, size);
	let submission = queue.submit([encoder.finish()]);
	let (sender, receiver) = std::sync::mpsc::channel();
	let slice = buffer.slice(..);
	slice.map_async(wgpu::MapMode::Read, move |result| {
		let _ = sender.send(result);
	});
	device.poll(wgpu::PollType::Wait { submission_index: Some(submission), timeout: Some(std::time::Duration::from_secs(30)) })?;
	receiver.try_recv()?.context("mapping the frame")?;
	let pixels = slice.get_mapped_range();
	ensure!(pixels.chunks_exact(4).all(|pixel| pixel == [0, 255, 0, 255]), "720p readback did not match the clear color");
	Ok(())
}

async fn probe(backends: wgpu::Backends, report: &mut Value) -> Result<()> {
	let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
		backends,
		flags: wgpu::InstanceFlags::ALLOW_UNDERLYING_NONCOMPLIANT_ADAPTER,
		..Default::default()
	});
	let adapter = instance.request_adapter(&Default::default()).await.context("requesting an offscreen adapter")?;
	let info = adapter.get_info();
	report["adapter"] = json!(info.name);
	report["driver"] = json!(info.driver);
	// SAFETY: only read the cached properties while the adapter is alive.
	if let Some(hal) = unsafe { adapter.as_hal::<wgpu::hal::api::Vulkan>() } {
		let properties = hal.physical_device_capabilities().properties();
		let api = properties.api_version;
		report["api"] = json!(format!("{}.{}.{}", vk::api_version_major(api), vk::api_version_minor(api), vk::api_version_patch(api)));
		report["driver"] = json!(format!("{} {} ({})", info.driver, info.driver_info, properties.driver_version).trim());
	} else {
		report["api"] = json!(info.driver_info);
	}
	let descriptor = wgpu::DeviceDescriptor {
		required_limits: wgpu::Limits::downlevel_webgl2_defaults().using_alignment(adapter.limits()),
		memory_hints: wgpu::MemoryHints::MemoryUsage,
		..Default::default()
	};
	let (device, queue) = adapter.request_device(&descriptor).await.context("creating device")?;
	draw_frame(&device, &queue)
}

fn main() -> ExitCode {
	let started = Instant::now();
	log::set_logger(&WARNINGS).unwrap();
	log::set_max_level(log::LevelFilter::Warn);
	let mut failures = Vec::new();
	let mut report = Value::Null;
	for (name, backend) in [("vulkan", wgpu::Backends::VULKAN), ("gles", wgpu::Backends::GL)] {
		if !wgpu::Instance::enabled_backend_features().contains(backend) {
			continue;
		}
		report = json!({"backend":name, "adapter":null, "driver":null, "api":null, "frame_ok":false, "error":null});
		let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| pollster::block_on(probe(backend, &mut report))));
		let error = match attempt {
			Ok(Ok(())) => {
				report["frame_ok"] = json!(true);
				break;
			}
			Ok(Err(error)) => format!("{error:#}"),
			Err(payload) => payload.downcast_ref::<String>().cloned().unwrap_or_else(|| payload.downcast_ref::<&str>().unwrap_or(&"GPU panic").to_string()),
		};
		let warnings = WARNINGS.0.lock().unwrap().drain(..).collect::<Vec<_>>().join(", ");
		failures.push(format!("{name}: {error} {warnings}"));
	}
	report["ms"] = json!(started.elapsed().as_millis());
	let success = report["frame_ok"] == true;
	if !success {
		report["error"] = json!(failures.join(" | "));
	} else if !failures.is_empty() {
		eprintln!("{}", failures.join(" | "));
	}
	println!("{report}");
	if success { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
