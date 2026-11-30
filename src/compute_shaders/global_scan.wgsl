struct UBO {
    n: u32,
    w: u32,
    shift: u32,
    pingpong: u32,
};
@group(0) @binding(0) var<uniform> ubo: UBO;

@group(1) @binding(0) var<storage, read_write> global_buf: array<u32>;

var<workgroup> scan: array<u32, 256>;
var<workgroup> totals: array<u32, 16>;
var<workgroup> block_sum: u32;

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

    for (var bucket: u32 = 0u; bucket < 16u; bucket += 1u) {
        let bucket_offset = bucket * ubo.w;
        var sum: u32 = 0u;

        for (var base: u32 = 0u; base < ubo.w; base += 256u) {
            let idx = base + lid;
            var val: u32 = 0u;
            if (idx < ubo.w) {
                val = global_buf[bucket_offset + idx];
            }
            scan[lid] = val;
            workgroupBarrier();

            var stride: u32 = 1u;
            for (var d: u32 = 0u; d < 8u; d += 1u) {
                let i = (lid + 1u) * (stride << 1u) - 1u;
                if (i < 256u) {
                    scan[i] += scan[i - stride];
                }
                stride <<= 1u;
                workgroupBarrier();
            }

            if (lid == 255u) {
                block_sum = scan[255u];
                scan[255u] = 0u;
            }
            workgroupBarrier();

            for (var d: u32 = 0u; d < 8u; d += 1u) {
                let i = (lid + 1u) * stride - 1u;
                stride >>= 1u;
                if (i < 256u) {
                    let l = scan[i - stride];
                    let r = scan[i];
                    scan[i - stride] = r;
                    scan[i] = r + l;
                }
                workgroupBarrier();
            }

            if (idx < ubo.w) {
                global_buf[bucket_offset + idx] = sum + scan[lid];
            }
            sum += block_sum;
            workgroupBarrier();
        }

        if (lid == 0u) {
            totals[bucket] = sum;
        }
    }
    workgroupBarrier();

    if (lid == 0u) {
        var a: u32 = 0u;
        for (var b: u32 = 0u; b < 16u; b += 1u) {
            global_buf[16u * ubo.w + b] = a;
            a += totals[b];
        }
    }
}
