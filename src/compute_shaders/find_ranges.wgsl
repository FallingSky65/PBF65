struct Params {
    n: u32,         // number of particles
    m: u32,         // maximum number of neighbors, assume 64?
    num_cells: u32, // number of cells
    dt: f32,        // time step
    h: f32,         // smoothing radius
    rho0: f32,      // rest density
    cfm_epsilon: f32, // relaxation term epsilon in eqn 11
    s_corr_k: f32,  // k = 0.1 for s_corr calculation in eqn 13
    s_corr_n: f32,  // n = 4 for s_corr calculation in eqn 13
    gravity: f32,   // downwards (y-) acceleration due to gravity
    vorticity_eps: f32, // vorticity confinement strength in eqn 16
    xsph_c: f32,    // c = 0.01 XSPH viscosity coefficient in eqn 17
};
@group(0) @binding(0) var<uniform> params: Params;

@group(1) @binding(0) var<storage, read> cellhash1: array<u32>;
@group(1) @binding(1) var<storage, read> particleid1: array<u32>;
@group(1) @binding(2) var<storage, read> predpos1: array<vec3<f32>>;
@group(1) @binding(3) var<storage, read> pos1: array<vec3<f32>>;
@group(1) @binding(4) var<storage, read_write> cell_ranges: array<vec2<u32>>;
@group(1) @binding(5) var<storage, read_write> predpos2: array<vec3<f32>>;
@group(1) @binding(6) var<storage, read_write> pos2: array<vec3<f32>>;

@compute
@workgroup_size(256)
fn main(
    @builtin(global_invocation_id) global_invocation_id: vec3<u32>
) {
    let gid = global_invocation_id.x;
    if (gid >= params.n) {
        return;
    }

    if (gid == 0u || cellhash1[gid] != cellhash1[gid-1u]) {
        cell_ranges[cellhash1[gid]].x = gid;
    }
    if (gid == params.n - 1u || cellhash1[gid] != cellhash1[gid+1u]) {
        cell_ranges[cellhash1[gid]].y = gid + 1u;
    }
    
    predpos2[gid] = predpos1[particleid1[gid]];
    pos2[gid] = pos1[particleid1[gid]];
}
