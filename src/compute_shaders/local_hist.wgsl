struct UBO {
    n: u32,
    w: u32,
    shift: u32,
    pingpong: u32,
};
@group(0) @binding(0) var<uniform> ubo: UBO;

@group(1) @binding(0) var<storage, read> cellhash1: array<u32>;
@group(1) @binding(1) var<storage, read> cellhash2: array<u32>;
@group(1) @binding(2) var<storage, read_write> global_buf: array<u32>;

var<workgroup> local_hist: array<atomic<u32>, 16>;

@compute
@workgroup_size(256)
fn main(
    @builtin(global_invocation_id) global_invocation_id: vec3<u32>,
    @builtin(local_invocation_id) local_invocation_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
    let gid = global_invocation_id.x;
    let lid = local_invocation_id.x;
    let wid = workgroup_id.x;
    
    if (lid < 16u) {
        atomicStore(&local_hist[lid], 0u);
    }
    workgroupBarrier();

    if (gid < ubo.n) {
        var cellhash: u32 = 0u;
        if (ubo.pingpong == 0u) {
            cellhash = cellhash1[gid];
        } else {
            cellhash = cellhash2[gid];
        }
        let digit = (cellhash >> ubo.shift) & 0xFu;
        atomicAdd(&local_hist[digit], 1u);
    }
    workgroupBarrier();

    if (lid < 16) {
        let count = atomicLoad(&local_hist[lid]);
        global_buf[lid * ubo.w + wid] = count;
    }
}
