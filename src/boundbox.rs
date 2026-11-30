use cgmath::SquareMatrix;
use wgpu::util::DeviceExt;

#[allow(unused)]
pub struct BoundBox {
    boundbox: cgmath::Matrix4<f32>,
    buffer: wgpu::Buffer,
    pub bind_group_layout: wgpu::BindGroupLayout,
    pub bind_group: wgpu::BindGroup,
    pub vertex_buffer: wgpu::Buffer,
    boxradius: f32,
    t: f32,
    //t0: instant::Instant,
}

impl BoundBox {
    pub fn new(boxradius: f32, device: &wgpu::Device) -> Self {
        let boundbox = cgmath::Matrix4::from_scale(boxradius);
        let boundbox_raw: [[f32; 4]; 4] = boundbox.into();
        
        let buffer = device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("BoundBox Buffer"),
                contents: bytemuck::cast_slice(&[boundbox_raw]),
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            }
        );
        
        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }
            ],
            label: Some("boundbox_bind_group_layout"),
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }
            ],
            label: Some("boundbox_bind_group"),
        });
   
        const BOX_VERTICES: [[[f32; 3]; 2]; 12] = [
            [[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0]],
            [[-1.0, -1.0, -1.0], [-1.0, 1.0, -1.0]],
            [[-1.0, -1.0, -1.0], [-1.0, -1.0, 1.0]],
            [[1.0, -1.0, -1.0], [1.0, 1.0, -1.0]],
            [[1.0, 1.0, -1.0], [-1.0, 1.0, -1.0]],
            [[-1.0, 1.0, -1.0], [-1.0, 1.0, 1.0]],
            [[-1.0, 1.0, 1.0], [-1.0, -1.0, 1.0]],
            [[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0]],
            [[1.0, -1.0, 1.0], [1.0, -1.0, -1.0]],
            [[-1.0, 1.0, 1.0], [1.0, 1.0, 1.0]],
            [[1.0, -1.0, 1.0], [1.0, 1.0, 1.0]],
            [[1.0, 1.0, -1.0], [1.0, 1.0, 1.0]],
        ];
        
        let vertex_buffer = device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: Some("Box Vertex Buffer"),
                contents: bytemuck::cast_slice(&BOX_VERTICES),
                usage: wgpu::BufferUsages::VERTEX,
            }
        );

        //let t0 = instant::Instant::now();
        let t = 0.0;

        Self { boundbox, buffer, bind_group_layout, bind_group, vertex_buffer, boxradius, t }
    }

    pub fn get_mats(&self) -> ([[f32; 4]; 4], [[f32; 4]; 4]) {
        let box_mat: [[f32; 4]; 4] = self.boundbox.into();
        let box_inv: [[f32; 4]; 4] = self.boundbox.invert().unwrap().into();
        (box_mat, box_inv)
    }

    pub fn update(&mut self, queue: &wgpu::Queue, dt: f32) {
        // let t: f32 = self.t0.elapsed().as_secs_f32() * 0.6;
        self.t += dt;

        //self.boundbox = cgmath::Matrix4::from_angle_z(cgmath::Rad(0.5 * t)) * cgmath::Matrix4::from_scale(self.boxradius);
        self.boundbox = cgmath::Matrix4::from_nonuniform_scale(self.boxradius * (2.0 + 0.3 * (2.5 * self.t).sin()), self.boxradius, self.boxradius);
        let boundbox_raw: [[f32; 4]; 4] = self.boundbox.into();
        queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&[boundbox_raw]));
    }
}
