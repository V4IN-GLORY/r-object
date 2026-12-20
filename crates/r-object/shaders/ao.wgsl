// Screen-space ambient occlusion in the manner of the open literature (a disk of samples against the pixel's plane with
// a range falloff, a depth-aware blur, a joint bilateral upsampling), its figures fitted to Studio's pictures
// (render::ao). The opaque parts' depth, the farthest of a pixel's 4 samples, halved to the farthest of 2 x 2 pixels;
// the occlusion of each half-resolution pixel by a spiral of samples turned per pixel; the results blurred at half
// resolution; then each pixel's of the four round it, by their distance and depth. The surfaces' flat ambient and sky
// light take it (mesh.wgsl).

struct AoParams {
	// xyz the camera's forward, w its near plane
	forward: vec4<f32>,
	// xyz what a unit of ndc x adds to the ray through a pixel (one stud deep), w the disk's radius
	// (half-resolution pixels)
	right: vec4<f32>,
	// xyz what a unit of ndc y adds, w the strength
	up: vec4<f32>,
	// x the depth tolerance's factor (studs per stud^power) and y its power of the view depth, z the range (studs), w
	// the sine a sample counts from
	params: vec4<f32>,
	// x the blur's tolerance (studs at 50 studs of view depth, growing as its square), y the difference in depth that
	// counts as none (a share of the depth), z the fade's view depth and w its width (studs)
	extra: vec4<f32>,
	// x what a sample far behind the pixel's plane still counts, y the square of that fall-off's reach (studs²)
	tail: vec4<f32>,
}

// each pixel's surface depth (the prepass's, the farthest covered sample's with several; 0: none)
@group(0) @binding(0) var depths: texture_2d<f32>;
// the normals at the pass's resolution (fs_ao_half: the surfaces'; fs_ao: the half-resolution ones)
@group(0) @binding(1) var normals: texture_2d<f32>;
@group(0) @binding(2) var<uniform> ao: AoParams;
// the half-resolution results: the disk's (fs_ao_blur), or the blurred ones (fs_ao_up)
@group(0) @binding(3) var occlusion: texture_2d<f32>;
// the multisampled prepass (fs_ao_resolve); its depth read as a float texture, as Mali-G71's Vulkan driver
// fails to make any pipeline that reads a multisampled depth texture
@group(0) @binding(5) var depth_samples: texture_multisampled_2d<f32>;
@group(0) @binding(6) var normal_samples: texture_multisampled_2d<f32>;
// the half-resolution depth, reversed as the surfaces' (0: none)
@group(0) @binding(7) var half_depths: texture_2d<f32>;

// the view depth of a reversed depth above 0
fn view_depth(depth: f32) -> f32 {
	return ao.forward.w / depth;
}

// The half-resolution depth and normal: the farthest of a half-resolution pixel's 2 x 2 pixels, with its normal
struct AoHalf {
	@location(0) depth: vec4<f32>,
	@location(1) normal: vec4<f32>,
}

@fragment
fn fs_ao_half(input: FullscreenOutput) -> AoHalf {
	let at = vec2<i32>(input.clip.xy) * 2;
	let last = vec2<i32>(textureDimensions(depths)) - 1;
	// reversed depth: 0 uncovered, smaller further
	var farthest = 2.0;
	var chosen = at;
	for (var y = 0; y < 2; y++) {
		for (var x = 0; x < 2; x++) {
			let q = min(at + vec2<i32>(x, y), last);
			let d = textureLoad(depths, q, 0).x;
			if (d < farthest) {
				farthest = d;
				chosen = q;
			}
		}
	}
	var output: AoHalf;
	output.depth = vec4<f32>(0.0);
	output.normal = vec4<f32>(0.0);
	if (farthest > 0.0) {
		output.depth.x = farthest;
		output.normal = textureLoad(normals, chosen, 0);
	}
	return output;
}

const SAMPLES: i32 = 16;

// the point a half-resolution pixel shows, the eye at the origin
fn point(pixel: vec2<i32>, size: vec2<f32>, depth: f32) -> vec3<f32> {
	let at = vec2<f32>(pixel) + 0.5;
	return (ao.forward.xyz + ao.right.xyz * (at.x / size.x * 2.0 - 1.0) + ao.up.xyz * (1.0 - at.y / size.y * 2.0)) * view_depth(depth);
}

// The occlusion of a half-resolution pixel C with normal n: each sample's point P counts as if t studs lower than it
// is over the pixel's plane, t growing with the view depth, v = P - n t - C:
// A = max(0, 1 - strength mean(max(0, v^.n - bias) (f^2 + tail (1 - |P - C|^4 / reach^4) (1 - f)^2 (1 - r / R)))), f = 1 - |P - C|^2 / range^2,
// r the sample's distance from the pixel and R the disk's radius,
// each bracket at least 0, faded out with the view depth.
@fragment
fn fs_ao(input: FullscreenOutput) -> @location(0) vec4<f32> {
	let pixel = vec2<i32>(input.clip.xy);
	let size = vec2<i32>(textureDimensions(half_depths));
	let surface = textureLoad(half_depths, pixel, 0).x;
	if (surface <= 0.0) {
		return vec4<f32>(1.0);
	}
	let depth = view_depth(surface);
	let fade = 1.0 / (1.0 + exp((depth - ao.extra.z) / ao.extra.w));
	if (fade < 0.002) {
		return vec4<f32>(1.0);
	}
	let n = textureLoad(normals, pixel, 0).xyz;
	let extent = vec2<f32>(size);
	let centre = point(pixel, extent, surface);
	let lower = n * (ao.params.x * pow(depth, ao.params.y));
	let range2 = ao.params.z * ao.params.z;
	// a golden-angle spiral, area-uniform, turned per pixel (interleaved gradient noise, Jimenez 2014); the blur
	// averages the turns
	let turn = fract(52.9829189 * fract(0.06711056 * f32(pixel.x) + 0.00583715 * f32(pixel.y))) * 6.2831853;
	var sum = 0.0;
	for (var i = 0; i < SAMPLES; i++) {
		let radius = sqrt((f32(i) + 0.5) / f32(SAMPLES)) * ao.right.w;
		let angle = f32(i) * 2.3999632 + turn;
		let q = pixel + vec2<i32>(round(vec2<f32>(cos(angle), sin(angle)) * radius));
		if (any(q < vec2<i32>(0)) || any(q >= size)) {
			continue;
		}
		let d = textureLoad(half_depths, q, 0).x;
		if (d <= 0.0) {
			continue;
		}
		let w = point(q, extent, d) - centre;
		let v = w - lower;
		let falloff = max(0.0, 1.0 - dot(w, w) / range2);
		// (beyond the range alone: nearer samples count as before)
		let reach = dot(w, w) / ao.tail.y;
		let far = sqrt(max(0.0, 1.0 - reach * reach)) * (1.0 - falloff);
		// (fading out across the disk: a far occluder darkens most beside its edge)
		sum += max(0.0, dot(v, n) * inverseSqrt(max(dot(v, v), 1e-12)) - ao.params.w) * (falloff * falloff + ao.tail.x * far * far * (1.0 - radius / ao.right.w));
	}
	let a = max(0.0, 1.0 - ao.up.w * sum / f32(SAMPLES));
	return vec4<f32>(1.0 - fade * (1.0 - a), 0.0, 0.0, 1.0);
}

// The half-resolution results blurred: the mean of the 5 x 5 round each, of those near its view depth
@fragment
fn fs_ao_blur(input: FullscreenOutput) -> @location(0) vec4<f32> {
	let pixel = vec2<i32>(input.clip.xy);
	let surface = textureLoad(half_depths, pixel, 0).x;
	if (surface <= 0.0) {
		return vec4<f32>(1.0);
	}
	let depth = view_depth(surface);
	let tolerance = ao.extra.x * (depth / 50.0) * (depth / 50.0);
	let last = vec2<i32>(textureDimensions(half_depths)) - 1;
	var sum = 0.0;
	var weights = 0.0;
	for (var dy = -2; dy <= 2; dy++) {
		for (var dx = -2; dx <= 2; dx++) {
			let offset = vec2<i32>(dx, dy);
			let q = clamp(pixel + offset, vec2<i32>(0), last);
			let d = textureLoad(half_depths, q, 0).x;
			// (its own always: half floats of a near surface may not tell it apart)
			if (all(offset == vec2<i32>(0)) || (d > 0.0 && abs(view_depth(d) - depth) <= tolerance)) {
				sum += textureLoad(occlusion, q, 0).x;
				weights += 1.0;
			}
		}
	}
	return vec4<f32>(sum / weights, 0.0, 0.0, 1.0);
}

// A pixel's occlusion: of the four half-resolution results round it, bilinearly, each over the difference between its
// depth and the pixel's (joint bilateral upsampling, Kopf et al. 2007), so at a step in depth its own side's
@fragment
fn fs_ao_up(input: FullscreenOutput) -> @location(0) vec4<f32> {
	let pixel = vec2<i32>(input.clip.xy);
	let surface = textureLoad(depths, pixel, 0).x;
	if (surface <= 0.0) {
		return vec4<f32>(1.0);
	}
	let depth = view_depth(surface);
	let last = vec2<i32>(textureDimensions(half_depths)) - 1;
	let texel = pixel / 2;
	let side = (pixel & vec2<i32>(1)) * 2 - 1;
	var sum = 0.0;
	var weights = 0.0;
	for (var i = 0; i < 4; i++) {
		let step = vec2<i32>(i & 1, i >> 1u);
		let q = clamp(texel + step * side, vec2<i32>(0), last);
		let d = textureLoad(half_depths, q, 0).x;
		if (d <= 0.0) {
			continue;
		}
		let near = vec2<f32>(0.75) - 0.5 * vec2<f32>(step);
		let w = near.x * near.y / (ao.extra.y * depth + abs(view_depth(d) - depth));
		sum += w * textureLoad(occlusion, q, 0).x;
		weights += w;
	}
	return vec4<f32>(select(1.0, sum / weights, weights > 0.0), 0.0, 0.0, 1.0);
}

// The multisampled prepass resolved to one sample per pixel: the farthest sample's depth and normal; a
// pixel with a sample no surface covers stays empty (depth 0), the background the farthest of all
struct Resolved {
	@location(0) depth: vec4<f32>,
	@location(1) normal: vec4<f32>,
}

@fragment
fn fs_ao_resolve(input: FullscreenOutput) -> Resolved {
	let pixel = vec2<i32>(input.clip.xy);
	var resolved: Resolved;
	resolved.depth = vec4<f32>(0.0);
	resolved.normal = vec4<f32>(0.0);
	// reversed depth: 0 uncovered, smaller further
	var farthest = 2.0;
	for (var s = 0; s < i32(textureNumSamples(depth_samples)); s++) {
		let d = textureLoad(depth_samples, pixel, s).x;
		if (d < farthest) {
			farthest = d;
			resolved.normal = vec4<f32>(textureLoad(normal_samples, pixel, s).xyz, 1.0);
		}
	}
	if (farthest <= 0.0) {
		resolved.normal = vec4<f32>(0.0);
		return resolved;
	}
	resolved.depth = vec4<f32>(farthest, 0.0, 0.0, 0.0);
	return resolved;
}

// The view's single-sampled depth of its opaque parts (render::Renderer::render_view's "scene depth"), from
// the prepass's draws of them: each pixel's first sample, where that pass would draw its middle
// (render::first_sample)
@fragment
fn fs_ao_first_sample(input: FullscreenOutput) -> @builtin(frag_depth) f32 {
	return textureLoad(depth_samples, vec2<i32>(input.clip.xy), 0).x;
}

// A clip's occlusion kept from frame to frame while its camera holds still (render::ao::AoHistory). A
// pixel's occlusion is a function of the AO's parameters, the surface depths within the disk's reach
// and its own normal, then of the occlusion and view depths within the blur's: where none of those
// changed, the kept occlusion is this frame's. Tiles of 16 x 16 AO pixels whose depths or normals
// changed bit for bit (`cs_ao_changed`, against the copies `cs_ao_keep` keeps) are listed with every
// tile within the blur's reach of them and the disk's reach of those (`cs_ao_tiles`); the disk and the
// blur run on those alone (`vs_ao_tile_half` places `fs_ao`'s and `fs_ao_blur`'s quads, `vs_ao_tile`
// `fs_ao_up`'s), the same arithmetic on the same values.

const HISTORY_TILE: u32 = 16u;
// where the disk's list of tiles starts in `tile_lists` (words)
const DISK_LIST: u32 = 64u;

// the last kept frame's surface depths and normals
@group(0) @binding(9) var kept_depths: texture_2d<f32>;
@group(0) @binding(10) var kept_normals: texture_2d<f32>;
// one word a tile: whether its depths or normals changed
@group(0) @binding(11) var<storage, read_write> tile_changed: array<u32>;
var<workgroup> group_changed: atomic<u32>;

@compute @workgroup_size(16, 16)
fn cs_ao_changed(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>, @builtin(local_invocation_index) index: u32, @builtin(num_workgroups) groups: vec3<u32>) {
	if (index == 0u) {
		atomicStore(&group_changed, 0u);
	}
	workgroupBarrier();
	let size = vec2<u32>(textureDimensions(depths));
	let pixel = group.xy * HISTORY_TILE + local.xy;
	if (all(pixel < size)) {
		let at = vec2<i32>(pixel);
		let depth = bitcast<u32>(textureLoad(depths, at, 0).x) != bitcast<u32>(textureLoad(kept_depths, at, 0).x);
		let normal = any(bitcast<vec4<u32>>(textureLoad(normals, at, 0)) != bitcast<vec4<u32>>(textureLoad(kept_normals, at, 0)));
		if (depth || normal) {
			atomicOr(&group_changed, 1u);
		}
	}
	workgroupBarrier();
	if (index == 0u) {
		tile_changed[group.y * groups.x + group.x] = atomicLoad(&group_changed);
	}
}

// this frame's depths and normals kept for the next: the changed tiles' (`keep_all` in `history.x`: all)
struct History {
	// x 1: keep every tile; y the tiles across; z the disk's reach and w the last pass's, in tiles
	params: vec4<u32>,
	// xy the AO targets' size in pixels, zw the half-resolution ones'
	size: vec4<f32>,
	// x where the last pass's list starts in `tile_lists` (a word), y the tiles
	lists: vec4<u32>,
}
@group(0) @binding(12) var<uniform> history: History;
@group(0) @binding(13) var keep_depths: texture_storage_2d<r32float, write>;
@group(0) @binding(14) var keep_normals: texture_storage_2d<rgba16float, write>;
@group(0) @binding(15) var<storage, read> changed_tiles: array<u32>;

@compute @workgroup_size(16, 16)
fn cs_ao_keep(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_id) local: vec3<u32>) {
	if (history.params.x == 0u && changed_tiles[group.y * history.params.y + group.x] == 0u) {
		return;
	}
	let size = vec2<u32>(textureDimensions(depths));
	let pixel = group.xy * HISTORY_TILE + local.xy;
	if (any(pixel >= size)) {
		return;
	}
	let at = vec2<i32>(pixel);
	textureStore(keep_depths, at, textureLoad(depths, at, 0));
	textureStore(keep_normals, at, textureLoad(normals, at, 0));
}

// the indirect arguments ([0, 4) the disk's and the blur's quads, [4, 8) the last pass's) and the lists of
// tiles (x | y << 16): the disk's and the blur's from word 64, the last pass's from `history.lists.x`
@group(0) @binding(16) var<storage, read_write> tile_lists: array<atomic<u32>>;

@compute @workgroup_size(64)
fn cs_ao_tiles(@builtin(global_invocation_id) id: vec3<u32>) {
	let across = history.params.y;
	let count = history.lists.y;
	let down = count / across;
	if (id.x == 0u) {
		atomicStore(&tile_lists[0], 6u);
		atomicStore(&tile_lists[2], 0u);
		atomicStore(&tile_lists[3], 0u);
		atomicStore(&tile_lists[4], 6u);
		atomicStore(&tile_lists[6], 0u);
		atomicStore(&tile_lists[7], 0u);
	}
	if (id.x >= count) {
		return;
	}
	let tile = vec2<i32>(i32(id.x % across), i32(id.x / across));
	let disk = i32(history.params.z);
	let up = i32(history.params.w);
	// the nearest changed tile, in tiles each way (the larger of the two), up to the disk's reach
	var nearest = disk + 1;
	for (var dy = -disk; dy <= disk; dy++) {
		for (var dx = -disk; dx <= disk; dx++) {
			let other = tile + vec2<i32>(dx, dy);
			if (any(other < vec2<i32>(0)) || other.x >= i32(across) || other.y >= i32(down)) {
				continue;
			}
			if (changed_tiles[u32(other.y) * across + u32(other.x)] != 0u) {
				nearest = min(nearest, max(abs(dx), abs(dy)));
			}
		}
	}
	let packed = u32(tile.x) | (u32(tile.y) << 16u);
	if (nearest <= disk) {
		let slot = atomicAdd(&tile_lists[1], 1u);
		atomicStore(&tile_lists[DISK_LIST + slot], packed);
	}
	if (nearest <= up) {
		let slot = atomicAdd(&tile_lists[5], 1u);
		atomicStore(&tile_lists[history.lists.x + slot], packed);
	}
}

// a tile's quad (two triangles over its 16 x 16 pixels, or its 8 x 8 half-resolution ones; the target's
// edge clips the last row and column)
fn tile_quad(index: u32, tile: u32, side: u32, size: vec2<f32>) -> FullscreenOutput {
	let corner = vec2<u32>(select(0u, 1u, index == 1u || index == 4u || index == 5u), select(0u, 1u, index == 2u || index == 3u || index == 5u));
	let pixel = vec2<f32>((vec2<u32>(tile & 0xffffu, tile >> 16u) + corner) * side);
	let x = pixel.x / size.x * 2.0 - 1.0;
	let y = 1.0 - pixel.y / size.y * 2.0;
	var output: FullscreenOutput;
	output.clip = vec4<f32>(x, y, 0.0, 1.0);
	output.ndc = vec2<f32>(x, y);
	return output;
}

@vertex
fn vs_ao_tile(@builtin(vertex_index) index: u32, @location(0) tile: u32) -> FullscreenOutput {
	return tile_quad(index, tile, HISTORY_TILE, history.size.xy);
}

@vertex
fn vs_ao_tile_half(@builtin(vertex_index) index: u32, @location(0) tile: u32) -> FullscreenOutput {
	return tile_quad(index, tile, HISTORY_TILE / 2u, history.size.zw);
}
