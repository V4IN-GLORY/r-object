//! The lean mobile shaders (render::mobile_fast_from_env) against the full ones: which draws and views they take, how far
//! a scene they draw strays from the full path's picture, and that what they don't cover falls back to the full shaders.

use super::*;
use crate::scene::build::{ModelBuilder, PartSpec};

/// An opaque instance of standard shading with nothing on it: what `fs_opaque_simple` draws
fn plain() -> InstanceData {
	InstanceData::zeroed()
}

#[test]
fn the_lean_shader_takes_only_what_it_draws() {
	assert!(is_simple_opaque(&plain()));
	let shaded = |shading: u32| is_simple_opaque(&InstanceData { flags: [shading, 0, 0, 0], ..plain() });
	assert!(shaded(materials::SHADING_NEON), "Neon without maps");
	for other in [materials::SHADING_GLASS, materials::SHADING_FORCEFIELD, materials::SHADING_UNLIT, materials::SHADING_JOINT, materials::SHADING_ADORN] {
		assert!(!shaded(other), "shading {other}");
	}
	for map in [TEX_COLOR, TEX_NORMAL, TEX_METALNESS, TEX_ROUGHNESS] {
		assert!(!is_simple_opaque(&InstanceData { flags: [materials::SHADING_NEON, map, 0, 0], ..plain() }), "Neon with map {map}: the full shader applies it before its Neon branch");
		assert!(is_simple_opaque(&InstanceData { flags: [materials::SHADING_STANDARD, map, 0, 0], ..plain() }), "map {map}");
	}
	// every texture flag but those it draws as fs_opaque does, one added later too
	for bit in 0..32 {
		let flag = 1u32 << bit;
		let taken = is_simple_opaque(&InstanceData { flags: [materials::SHADING_STANDARD, flag, 0, 0], ..plain() });
		assert_eq!(taken, SIMPLE_OPAQUE_FLAGS & flag != 0, "texture flag {flag}");
	}
	assert!(!is_simple_opaque(&InstanceData { flags: [materials::SHADING_STANDARD, TEX_COLOR | TEX_ALPHA_TINTMASK, 0, 0], ..plain() }), "TintMask");
	assert!(!is_simple_opaque(&InstanceData { flags: [materials::SHADING_STANDARD, TEX_COLOR | TEX_MATERIAL | TEX_ALPHA_TINTMASK, 0, 0], ..plain() }), "a material's TintMask");
	assert!(!is_simple_opaque(&InstanceData { flags: [materials::SHADING_STANDARD, 0, 1, 0], ..plain() }), "a surface type on a face (studs)");
	assert!(!is_simple_opaque(&InstanceData { params: [0.0, 0.0, 0.5, 0.0], ..plain() }), "Reflectance");
	assert!(!is_simple_opaque(&InstanceData { texture: [1.0, 0.0, 0.0, 0.0], ..plain() }), "far tiling");
	assert!(!is_simple_opaque(&InstanceData { lobe: [1.0, 0.0, 0.0, 0.0], ..plain() }), "Foil's lobe");
	assert!(!is_simple_opaque(&InstanceData { lobe: [0.0, 0.0, 4.0, 0.5], ..plain() }), "detail normals");
}

/// A view takes the lean shader only where it shades every simple part as `fs_opaque_simple` does: inside each radius.
#[test]
fn the_lean_shader_takes_only_views_it_shades() {
	let mut frame = FrameUniform::zeroed();
	frame.quality_shading = quality_shading(&crate::quality::Quality::top());
	frame.quality_focus = [0.0, 0.0, 0.0, crate::quality::Quality::top().back_light_radius];
	let near = [(Vec3::new(10.0, 0.0, 0.0), 2.0)];
	assert!(lean_opaque_view(&frame, near));
	assert!(lean_opaque_view(&frame, []), "nothing simple in view");
	assert!(!lean_opaque_view(&FrameUniform { counts: [1, 0, 0, 0], ..frame }, near), "a local light");
	assert!(!lean_opaque_view(&FrameUniform { atmosphere: [0.0, 0.0, 0.0, 1.0], ..frame }, near), "an Atmosphere");
	assert!(!lean_opaque_view(&FrameUniform { counts: [0, 0, 0, 8], ..frame }, near), "a ViewportFrame's world");
	// at 21: per pixel within 1,200 studs, the faces turned from the sun dark within 599.5 of the focus
	assert!(!lean_opaque_view(&frame, [(Vec3::new(598.0, 0.0, 0.0), 2.0)]), "a part reaching past the back-light radius");
	assert!(!lean_opaque_view(&FrameUniform { camera_position: [-1300.0, 0.0, 0.0, 1.0], ..frame }, near), "a part past the per-pixel radius from the camera");
	let mut low = frame;
	low.quality_shading = quality_shading(&crate::quality::Quality::for_environment(10, &crate::scene::environment::Environment::default()));
	assert!(!lean_opaque_view(&FrameUniform { camera_position: [400.0, 0.0, 0.0, 1.0], ..low }, near), "level 10: a part past the high quality's radius");
	assert!(lean_opaque_view(&low, near), "level 10: a part near the camera");
}

/// A renderer offline in a folder of its own, its pictures compared the full way and the lean
struct Bench {
	renderer: Renderer,
	state: std::path::PathBuf,
}

impl Bench {
	fn new(name: &str) -> Self {
		let state = std::env::temp_dir().join(format!("r-object-mobile-{name}-{}", std::process::id()));
		std::fs::create_dir_all(&state).unwrap();
		let assets = r_object_assets::Assets::new(r_object_assets::AssetConfig { offline: true, ..r_object_assets::AssetConfig::new(&state) });
		Self { renderer: Renderer::new(crate::render::test_gpu(), assets).expect("a renderer"), state }
	}

	/// The view's pixels drawn the full way and the lean way
	fn both(&self, scene: &Scene, view: &ViewRequest) -> (Vec<u8>, Vec<u8>) {
		let draw = |mobile: bool| {
			let (images, _) = self.renderer.with_mobile_fast(mobile).render(scene, std::slice::from_ref(view)).unwrap();
			images.into_iter().next().unwrap().rgba
		};
		(draw(false), draw(true))
	}
}

impl Drop for Bench {
	fn drop(&mut self) {
		let _ = std::fs::remove_dir_all(&self.state);
	}
}

/// The share of pixels whose every channel lies within `levels` of the other picture's
fn share_within(full: &[u8], lean: &[u8], levels: u8) -> f64 {
	let close = full.chunks(4).zip(lean.chunks(4)).filter(|(full, lean)| full[..3].iter().zip(&lean[..3]).all(|(full, lean)| full.abs_diff(*lean) <= levels)).count();
	close as f64 / (full.len() / 4) as f64
}

fn look(eye: Vec3, target: Vec3) -> ViewRequest {
	ViewRequest { width: 160, height: 120, camera: CameraSpec::LookAt { eye: eye.to_array(), target: target.to_array(), fov: 50.0 }, background: Background::Sky, ..Default::default() }
}

/// A row of parts the lean shader draws (Plastic and SmoothPlastic, 2022 materials, metal, Neon) on a floor, under the sun
/// and fog, drawn both ways: the lean path's approximations (material maps' mips, the sky's top level, the bloom's 2x2
/// taps, the occlusion at one sample) keep 97 % of the pixels within 2 levels and all within 8 (2026-12-20, an RTX 5080): bounded at 95 % and 99.8 %.
#[test]
fn the_lean_shaders_draw_close_to_the_full_ones() {
	let bench = Bench::new("close");
	let mut model = ModelBuilder::new("Row");
	model.part(&PartSpec { name: "Floor".into(), cframe: Affine3A::from_translation(Vec3::new(0.0, -0.5, 0.0)), size: Vec3::new(60.0, 1.0, 60.0), material: 816, ..Default::default() });
	// SmoothPlastic, Plastic, Wood, Slate, Brick, Grass, Metal, DiamondPlate, Neon
	let materials = [(272, [200, 60, 50]), (256, [60, 140, 220]), (512, [160, 110, 60]), (800, [90, 95, 100]), (848, [170, 80, 60]), (1280, [70, 150, 60]), (1088, [180, 180, 190]), (1040, [150, 150, 150]), (288, [255, 80, 200])];
	for (index, (material, color)) in materials.into_iter().enumerate() {
		let x = (index as f32 - 4.0) * 3.0;
		model.part(&PartSpec { name: format!("Part{index}"), cframe: Affine3A::from_translation(Vec3::new(x, 1.0, 0.0)), size: Vec3::new(2.0, 2.0, 2.0), color, material, ..Default::default() });
	}
	let mut scene = crate::scene::extract::extract(&model.into_document());
	(scene.environment.fog_start, scene.environment.fog_end, scene.environment.fog_color) = (10.0, 80.0, Vec3::new(0.6, 0.7, 0.8));
	let view = look(Vec3::new(4.0, 8.0, 18.0), Vec3::new(0.0, 1.0, 0.0));
	let (full, lean) = bench.both(&scene, &view);
	assert!(bench.renderer.pipelines.is_made(Key::OpaqueSimple(view_samples(&view, bench.renderer.two_samples), false)), "the lean opaque shader drew");
	let (within_2, within_8) = (share_within(&full, &lean, 2), share_within(&full, &lean, 8));
	assert!(within_2 >= 0.95 && within_8 >= 0.998, "within 2/255: {within_2:.4}, within 8/255: {within_8:.4}");
}

/// What the lean shader leaves to the full one draws as the full path draws it: studded Plastic (its surface types) and a
/// SurfaceAppearance in TintMask, lit where the occlusion adds nothing, come out the same both ways.
#[test]
fn what_the_lean_shader_leaves_draws_as_the_full_path_does() {
	let bench = Bench::new("fallback");
	let path = bench.state.join("mask.png");
	let texels: Vec<u8> = (0..64).flat_map(|index| [204, 128, 77, if index % 2 == 0 { 0 } else { 255 }]).collect();
	crate::output::write_png(&path, 8, 8, &texels, false).unwrap();
	let mut model = ModelBuilder::new("Fallback");
	model.part(&PartSpec { name: "Studs".into(), cframe: Affine3A::from_translation(Vec3::new(-3.0, 0.0, 0.0)), size: Vec3::new(4.0, 1.0, 4.0), material: 256, smooth: false, cast_shadow: false, ..Default::default() });
	model.part(&PartSpec { name: "Mask".into(), cframe: Affine3A::from_translation(Vec3::new(3.0, 0.0, 0.0)), size: Vec3::new(4.0, 1.0, 4.0), cast_shadow: false, ..Default::default() });
	let mut scene = crate::scene::extract::extract(&model.into_document());
	// lit by the sun alone: the occlusion, one sample a pixel on the mobile path, darkens no light here
	let environment = &mut scene.environment;
	(environment.ambient, environment.outdoor_ambient, environment.environment_diffuse_scale) = (Vec3::ZERO, Vec3::ZERO, 0.0);
	let mask = scene.parts.iter().position(|part| part.path.ends_with("Mask")).unwrap();
	Arc::make_mut(&mut scene.parts[mask]).surface_appearance = Some(crate::scene::SurfaceAppearance {
		pixelated: false,
		color_map: Some(format!("file:///{}", path.display().to_string().replace('\\', "/"))),
		normal_map: None,
		metalness_map: None,
		roughness_map: None,
		texture_pack: None,
		alpha_mode: 2,
		color: Vec3::new(0.3, 0.6, 0.9),
		emissive_mask: None,
		emissive_strength: 1.0,
		emissive_tint: Vec3::ONE,
	});
	let view = ViewRequest { background: Background::Color([0.0; 3]), bloom: false, ..look(Vec3::new(0.0, 12.0, 0.01), Vec3::ZERO) };
	let (full, lean) = bench.both(&scene, &view);
	let differ = full.chunks(4).zip(lean.chunks(4)).filter(|(full, lean)| full != lean).count();
	assert_eq!(differ, 0, "{differ} pixels differ");
}
