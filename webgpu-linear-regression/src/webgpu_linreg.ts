export interface BenchmarkMetrics {
    nSamples: number;
    nFeatures: number;
    epochs: number;
    transferHostToDeviceMs: number;
    shaderCompileAndWarmupMs: number;
    totalTrainingMs: number;
    avgEpochMs: number;
    transferDeviceToHostMs: number;
    mse: number;
    r2: number;
    weights: Float32Array;
}

export class WebGPULinearRegression {
    private device!: GPUDevice;
    private errorPipeline!: GPUComputePipeline;
    private gradPipeline!: GPUComputePipeline;
    private updatePipeline!: GPUComputePipeline;
    private bindGroupLayout!: GPUBindGroupLayout;

    async init(shaderCode: string): Promise<void> {
        if (!navigator.gpu) {
            throw new Error("WebGPU no está soportado en este navegador.");
        }
        const adapter = await navigator.gpu.requestAdapter({
            powerPreference: "high-performance",
            
        });
        if (!adapter) {
            throw new Error("No se encontró un adaptador GPU compatible.");
        }
        // Solicitar límites altos de buffer para datasets grandes (N = 10^6, D = 100+)
        this.device = await adapter.requestDevice({
            requiredLimits: {
                maxStorageBufferBindingSize: adapter.limits.maxStorageBufferBindingSize,
                maxBufferSize: adapter.limits.maxBufferSize,
            },
        });

        const shaderModule = this.device.createShaderModule({
            label: "LinearRegressionWGSL",
            code: shaderCode,
        });

        this.bindGroupLayout = this.device.createBindGroupLayout({
            entries: [
                { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: "uniform" } },
                { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
                { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: "read-only-storage" } },
                { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
                { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
                { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: "storage" } },
            ],
        });

        const pipelineLayout = this.device.createPipelineLayout({
            bindGroupLayouts: [this.bindGroupLayout],
        });

        this.errorPipeline = this.device.createComputePipeline({
            layout: pipelineLayout,
            compute: { module: shaderModule, entryPoint: "compute_error" },
        });

        this.gradPipeline = this.device.createComputePipeline({
            layout: pipelineLayout,
            compute: { module: shaderModule, entryPoint: "compute_gradient" },
        });

        this.updatePipeline = this.device.createComputePipeline({
            layout: pipelineLayout,
            compute: { module: shaderModule, entryPoint: "update_weights" },
        });
    }

    /**
     * Entrena el modelo y mide todas las métricas de rendimiento.
     * @param XColMajor Matriz X en formato Column-Major (tamaño m * d)
     * @param y Vector objetivo (tamaño m)
     */
    async fit(
        XColMajor: Float32Array,
        y: Float32Array,
        m: number,
        d: number,
        alpha: number = 0.01,
        epochs: number = 100,
        warmupEpochs: number = 5
    ): Promise<BenchmarkMetrics> {
        // 1. Medición de transferencia Host (CPU) -> Device (GPU)
        const tTransferStart = performance.now();

        const uniformData = new ArrayBuffer(16);
        const uniformView = new DataView(uniformData);
        uniformView.setUint32(0, m, true);
        uniformView.setUint32(4, d, true);
        uniformView.setFloat32(8, alpha, true);
        uniformView.setUint32(12, 0, true);

        const uniformBuffer = this.device.createBuffer({
            size: 16,
            usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        this.device.queue.writeBuffer(uniformBuffer, 0, uniformData);

        const xBuffer = this.createStorageBuffer(XColMajor, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);
        const yBuffer = this.createStorageBuffer(y, GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST);

        const thetaInit = new Float32Array(d); // Inicializado en ceros
        const thetaBuffer = this.createStorageBuffer(
            thetaInit,
            GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
        );

        const errorBuffer = this.device.createBuffer({
            size: m * 4,
            usage: GPUBufferUsage.STORAGE,
        });

        const gradBuffer = this.device.createBuffer({
            size: d * 4,
            usage: GPUBufferUsage.STORAGE,
        });

        const readbackBuffer = this.device.createBuffer({
            size: d * 4,
            usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });

        const bindGroup = this.device.createBindGroup({
            layout: this.bindGroupLayout,
            entries: [
                { binding: 0, resource: { buffer: uniformBuffer } },
                { binding: 1, resource: { buffer: xBuffer } },
                { binding: 2, resource: { buffer: yBuffer } },
                { binding: 3, resource: { buffer: thetaBuffer } },
                { binding: 4, resource: { buffer: errorBuffer } },
                { binding: 5, resource: { buffer: gradBuffer } },
            ],
        });

        await this.device.queue.onSubmittedWorkDone();
        const transferHostToDeviceMs = performance.now() - tTransferStart;

        const workgroupsError = Math.ceil(m / 256);
        const workgroupsGrad = d;
        const workgroupsUpdate = Math.ceil(d / 64);

        const runOneEpoch = () => {
            const encoder = this.device.createCommandEncoder();

            const pass1 = encoder.beginComputePass();
            pass1.setPipeline(this.errorPipeline);
            pass1.setBindGroup(0, bindGroup);
            pass1.dispatchWorkgroups(workgroupsError);
            pass1.end();

            const pass2 = encoder.beginComputePass();
            pass2.setPipeline(this.gradPipeline);
            pass2.setBindGroup(0, bindGroup);
            pass2.dispatchWorkgroups(workgroupsGrad);
            pass2.end();

            const pass3 = encoder.beginComputePass();
            pass3.setPipeline(this.updatePipeline);
            pass3.setBindGroup(0, bindGroup);
            pass3.dispatchWorkgroups(workgroupsUpdate);
            pass3.end();

            this.device.queue.submit([encoder.finish()]);
        };

        // 2. Fase de Warm-up (compilación JIT de shaders en el driver)
        const tWarmupStart = performance.now();
        for (let w = 0; w < warmupEpochs; w++) {
            runOneEpoch();
        }
        await this.device.queue.onSubmittedWorkDone();
        const shaderCompileAndWarmupMs = performance.now() - tWarmupStart;

        // Reiniciar pesos theta a 0 antes del entrenamiento cronometrado
        this.device.queue.writeBuffer(thetaBuffer, 0, thetaInit);
        await this.device.queue.onSubmittedWorkDone();

        // 3. Bucle principal de entrenamiento cronometrado
        const tTrainStart = performance.now();
        for (let epoch = 0; epoch < epochs; epoch++) {
            runOneEpoch();
        }
        await this.device.queue.onSubmittedWorkDone();
        const totalTrainingMs = performance.now() - tTrainStart;

        // 4. Lectura de resultados Device (GPU) -> Host (CPU)
        const tReadbackStart = performance.now();
        const copyEncoder = this.device.createCommandEncoder();
        copyEncoder.copyBufferToBuffer(thetaBuffer, 0, readbackBuffer, 0, d * 4);
        this.device.queue.submit([copyEncoder.finish()]);

        await readbackBuffer.mapAsync(GPUMapMode.READ);
        const weights = new Float32Array(readbackBuffer.getMappedRange().slice(0));
        readbackBuffer.unmap();
        const transferDeviceToHostMs = performance.now() - tReadbackStart;

        // Cálculo de MSE y R^2 para verificación de precisión fp32
        const { mse, r2 } = this.evaluateMetrics(XColMajor, y, weights, m, d);

        // Liberar memoria VRAM
        uniformBuffer.destroy();
        xBuffer.destroy();
        yBuffer.destroy();
        thetaBuffer.destroy();
        errorBuffer.destroy();
        gradBuffer.destroy();
        readbackBuffer.destroy();

        return {
            nSamples: m,
            nFeatures: d,
            epochs,
            transferHostToDeviceMs,
            shaderCompileAndWarmupMs,
            totalTrainingMs,
            avgEpochMs: totalTrainingMs / epochs,
            transferDeviceToHostMs,
            mse,
            r2,
            weights,
        };
    }

    private createStorageBuffer(data: Float32Array, usage: GPUBufferUsageFlags): GPUBuffer {
        const buffer = this.device.createBuffer({
            size: data.byteLength,
            usage,
            mappedAtCreation: true,
        });
        new Float32Array(buffer.getMappedRange()).set(data);
        buffer.unmap();
        return buffer;
    }

    private evaluateMetrics(
        XColMajor: Float32Array,
        y: Float32Array,
        theta: Float32Array,
        m: number,
        d: number
    ): { mse: number; r2: number } {
        let ssRes = 0;
        let ySum = 0;
        for (let i = 0; i < m; i++) {
            ySum += y[i];
        }
        const yMean = ySum / m;
        let ssTot = 0;

        for (let i = 0; i < m; i++) {
            let pred = 0;
            for (let j = 0; j < d; j++) {
                pred += XColMajor[j * m + i] * theta[j];
            }
            const err = y[i] - pred;
            ssRes += err * err;
            const diffMean = y[i] - yMean;
            ssTot += diffMean * diffMean;
        }

        const mse = ssRes / m;
        const r2 = 1 - ssRes / ssTot;
        return { mse, r2 };
    }
}