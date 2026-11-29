struct UBO {
    n: u32,
    w: u32,
    shift: u32,
    pingpong: u32,
};
@group(0) @binding(0) var<uniform> ubo: UBO;

@group(1) @binding(0) var<storage, read> global_buf: array<u32>;
@group(1) @binding(1) var<storage, read_write> cellhash1: array<u32>;
@group(1) @binding(2) var<storage, read_write> cellhash2: array<u32>;
@group(1) @binding(3) var<storage, read_write> particleid1: array<u32>;
@group(1) @binding(4) var<storage, read_write> particleid2: array<u32>;

var<workgroup> digits: array<u32, 256>;
var<workgroup> scan: array<u32, 256>;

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

    var cellhash: u32 = 0u;
    var particleid: u32 = 0u;
    var digit: u32 = 16u;
    if (gid < ubo.n) {
        if (ubo.pingpong == 0u) {
            cellhash = cellhash1[gid];
            particleid = particleid1[gid];
        } else {
            cellhash = cellhash2[gid];
            particleid = particleid2[gid];
        }
        digit = (cellhash >> ubo.shift) & 0xFu;
    }

    digits[lid] = digit;
    workgroupBarrier();

    var local_rank: u32 = 0u;
        
    for (var bucket: u32 = 0u; bucket < 16u; bucket += 1u) {
        scan[lid] = select(0u, 1u, digits[lid] == bucket);
        workgroupBarrier();

        var stride: u32 = 1u;
        for (var d: u32 = 0u; d < 8u; d += 1u) {
            let idx = (lid + 1u) * (stride << 1u) - 1u;
            if (idx < 256u) {
                scan[idx] += scan[idx - stride];
            }
            stride <<= 1u;
            workgroupBarrier();
        }

        if (lid == 255u) {
            scan[255u] = 0u;
        }
        workgroupBarrier();

        for (var d: u32 = 0u; d < 8u; d += 1u) {
            let idx = (lid + 1u) * stride - 1u;
            stride >>= 1u;
            if (idx < 256u) {
                let l = scan[idx - stride];
                let r = scan[idx];
                scan[idx - stride] = r;
                scan[idx] = r + l;
            }
            workgroupBarrier();
        }

        if (digit == bucket) {
            local_rank = scan[lid];
        }
        workgroupBarrier();
    }

    if (gid >= ubo.n) { return; }

    let dst = global_buf[16u * ubo.w + digit] + global_buf[digit * ubo.w + wid] + local_rank;

    if (ubo.pingpong == 0u) {
        cellhash2[dst] = cellhash;
        particleid2[dst] = particleid;
    } else {
        cellhash1[dst] = cellhash;
        particleid1[dst] = particleid;
    }
}
