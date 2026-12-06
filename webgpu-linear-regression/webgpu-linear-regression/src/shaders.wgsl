struct Uniforms {
    m: u32,          // Número de instancias (filas)
    d: u32,          // Número de características (incluyendo bias)
    alpha: f32,      // Tasa de aprendizaje
    _pad: u32,       // Padding para alineación a 16 bytes
};

@group(0) @binding(0) var<uniform> params: Uniforms;
// X almacenada en formato Column-Major: elemento (i, j) está en X[j * m + i]
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> y: array<f32>;
@group(0) @binding(3) var<storage, read_write> theta: array<f32>;
@group(0) @binding(4) var<storage, read_write> error_buf: array<f32>;
@group(0) @binding(5) var<storage, read_write> grad: array<f32>;

// KERNEL 1: Predicción y error residual -> e[i] = (X * theta)[i] - y[i]
@compute @workgroup_size(256)
fn compute_error(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.m) {
        return;
    }

    var pred: f32 = 0.0;
    for (var j: u32 = 0u; j < params.d; j = j + 1u) {
        pred += X[j * params.m + i] * theta[j];
    }
    error_buf[i] = pred - y[i];
}

// KERNEL 2: Gradiente mediante reducción paralela en memoria compartida
// Un workgroup procesa una característica j completa
var<workgroup> shared_sum: array<f32, 256>;

@compute @workgroup_size(256)
fn compute_gradient(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let j = wid.x;
    if (j >= params.d) {
        return;
    }

    let tid = lid.x;
    let col_offset = j * params.m;
    var local_acc: f32 = 0.0;

    // Lectura coalescente: hilos consecutivos leen direcciones contiguas de X
    for (var i: u32 = tid; i < params.m; i = i + 256u) {
        local_acc += X[col_offset + i] * error_buf[i];
    }

    shared_sum[tid] = local_acc;
    workgroupBarrier();

    // Reducción en árbol dentro del workgroup (256 -> 128 -> ... -> 1)
    for (var stride: u32 = 128u; stride > 0u; stride = stride >> 1u) {
        if (tid < stride) {
            shared_sum[tid] += shared_sum[tid + stride];
        }
        workgroupBarrier();
    }

    if (tid == 0u) {
        grad[j] = shared_sum[0];
    }
}

// KERNEL 3: Actualización de parámetros -> theta[j] := theta[j] - (alpha / m) * grad[j]
@compute @workgroup_size(64)
fn update_weights(@builtin(global_invocation_id) gid: vec3<u32>) {
    let j = gid.x;
    if (j >= params.d) {
        return;
    }

    let lr_scaled = params.alpha / f32(params.m);
    theta[j] = theta[j] - lr_scaled * grad[j];
}