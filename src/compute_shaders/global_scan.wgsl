struct UBO {
    n: u32,
    w: u32,
    shift: u32,
    pingpong: u32,
};
@group(0) @binding(0) var<uniform> ubo: UBO;

@group(1) @binding(0) var<storage, read_write> global_buf: array<u32>;

var<workgroup> totals: array<u32, 16>;

@compute
@workgroup_size(16)
fn main(
    @builtin(global_invocation_id) global_invocation_id: vec3<u32>,
    @builtin(local_invocation_id) local_invocation_id: vec3<u32>,
    @builtin(workgroup_id) workgroup_id: vec3<u32>,
) {
    let gid = global_invocation_id.x;
    let lid = local_invocation_id.x;
    let wid = workgroup_id.x;

    var sum = global_buf[lid * ubo.w];
    global_buf[lid * ubo.w] = 0u;
    for (var i: u32 = 1u; i < ubo.w; i += 1u) {
        let temp = global_buf[lid * ubo.w + i];
        global_buf[lid * ubo.w + i] = sum;
        sum += temp;
    }

    totals[lid] = sum;
    workgroupBarrier();

    if (lid == 0u) {
        global_buf[16u * ubo.w] = 0u;
        for (var i: u32 = 1u; i < 16u; i += 1u) {
            global_buf[16u * ubo.w + i] = global_buf[16u * ubo.w + i - 1u] + totals[i - 1u];
        }
    }
}
