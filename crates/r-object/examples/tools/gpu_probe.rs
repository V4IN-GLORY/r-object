//! Whether this machine can draw and read back a frame on the device r-object makes (render::gpu::Gpu::new,
//! so the same backend choice, limits and checks), as one JSON line: `cargo run -p r-object --release
//! --example tools -- gpu_probe`. R_OBJECT_BACKEND picks the backend (`gles` on Android). Exits nonzero when the
//! device can't be made or the 720p readback doesn't match its clear color.

use anyhow::{Context, Result, ensure};
use ash::vk;
use r_object::render::gpu::Gpu;
use serde_json::{Value, json};
use std::{process::ExitCode, time::Instant};

fn draw_frame(gpu: &Gpu) -> Result<()> {
	let size = wgpu::Extent3d { width: 1280, height: 720, depth_or_array_layers: 1 };
	let row = size.width * 4;
	let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
		label: None,
		size,
		mip_level_count: 1,
		sample_count: 1,
		dimension: wgpu::TextureDimension::D2,
		format: wgpu::TextureFormat::Rgba8Unorm,
		usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
		view_formats: &[],
	});
	let buffer = gpu.device.create_buffer(&wgpu::BufferDescriptor {
		label: None,
		size: u64::from(row * size.height),
		usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
		mapped_at_creation: false,
	});
	let view = texture.create_view(&Default::default());
	let mut encoder = gpu.device.create_command_encoder(&Default::default());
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
	let submission = gpu.submit([encoder.finish()]);
	let (sender, receiver) = std::sync::mpsc::channel();
	let slice = buffer.slice(..);
	slice.map_async(wgpu::MapMode::Read, move |result| {
		let _ = sender.send(result);
	});
	gpu.wait_mapped(submission, &receiver)?.context("mapping the frame")?;
	let pixels = slice.get_mapped_range();
	ensure!(pixels.chunks_exact(4).all(|pixel| pixel == [0, 255, 0, 255]), "720p readback did not match the clear color");
	Ok(())
}

fn probe(report: &mut Value) -> Result<()> {
	let gpu = Gpu::new()?;
	let info = &gpu.adapter_info;
	report["backend"] = json!(format!("{:?}", info.backend));
	report["adapter"] = json!(info.name);
	report["driver"] = json!(info.driver);
	report["api"] = json!(info.driver_info);
	// SAFETY: only the cached properties are read, while the adapter is alive
	if let Some(hal) = unsafe { gpu.adapter.as_hal::<wgpu::hal::api::Vulkan>() } {
		let properties = hal.physical_device_capabilities().properties();
		let api = properties.api_version;
		report["api"] = json!(format!("{}.{}.{}", vk::api_version_major(api), vk::api_version_minor(api), vk::api_version_patch(api)));
		report["driver"] = json!(format!("{} {} ({})", info.driver, info.driver_info, properties.driver_version).trim());
	}
	draw_frame(&gpu)
}

pub fn main() -> ExitCode {
	let started = Instant::now();
	let mut report = json!({"backend":null, "adapter":null, "driver":null, "api":null, "frame_ok":false, "error":null});
	// a driver's validation failure panics inside wgpu: reported like any other failure
	let attempt = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| probe(&mut report)));
	let error = match attempt {
		Ok(Ok(())) => None,
		Ok(Err(error)) => Some(format!("{error:#}")),
		Err(payload) => Some(payload.downcast_ref::<String>().cloned().unwrap_or_else(|| payload.downcast_ref::<&str>().unwrap_or(&"GPU panic").to_string())),
	};
	report["frame_ok"] = json!(error.is_none());
	report["error"] = json!(error);
	report["ms"] = json!(started.elapsed().as_millis());
	println!("{report}");
	if error.is_none() { ExitCode::SUCCESS } else { ExitCode::FAILURE }
}
