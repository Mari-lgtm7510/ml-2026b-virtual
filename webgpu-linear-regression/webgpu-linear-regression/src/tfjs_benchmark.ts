import * as tf from "@tensorflow/tfjs";
import "@tensorflow/tfjs-backend-webgpu";

export interface TFJSBenchmarkMetrics {
    backend: string;
    nSamples: number;
    nFeatures: number;
    epochs: number;
    transferHostToDeviceMs: number;
    shaderCompileAndWarmupMs: number;
    totalTrainingMs: number;
    avgEpochMs: number;
    mse: number;
    r2: number;
}

export async function runTFJSBenchmarkForConfig(
    backendName: "webgpu" | "webgl",
    XRowMajor: Float32Array,
    yArray: Float32Array,
    m: number,
    d: number,
    alpha: number,
    epochs: number
): Promise<TFJSBenchmarkMetrics> {
    
    if (backendName === "webgl") {
        tf.env().set("WEBGL_DELETE_TEXTURE_THRESHOLD", 0);
    }

    if (tf.getBackend() !== backendName) {
        await tf.setBackend(backendName);
        await tf.ready();
    }

    // 1. Transferencia Host -> Device (Creación de tensores en GPU)
    const tH2DStart = performance.now();
    const X = tf.tensor2d(XRowMajor, [m, d], "float32");
    const y = tf.tensor2d(yArray, [m, 1], "float32");
    let theta = tf.zeros([d, 1], "float32");
    await theta.data(); // Sincronización explícita
    const transferHostToDeviceMs = performance.now() - tH2DStart;

    const lrDivM = tf.scalar(alpha / m, "float32");

    const trainStep = () => {
        const nextTheta = tf.tidy(() => {
            const pred = tf.matMul(X, theta);
            const err = tf.sub(pred, y);
            const grad = tf.matMul(X, err, true, false);
            return tf.sub(theta, tf.mul(grad, lrDivM));
        });
        theta.dispose();
        theta = nextTheta;
    };

    // 2. Warm-up (Compilación JIT de shaders)
    const tWarmupStart = performance.now();
    for (let w = 0; w < 5; w++) {
        trainStep();
    }
    await theta.data();
    const shaderCompileAndWarmupMs = performance.now() - tWarmupStart;

    // Reiniciar pesos a cero antes de medir las 100 épocas reales
    theta.dispose();
    theta = tf.zeros([d, 1], "float32");
    await theta.data();

    // 3. Entrenamiento cronometrado (con respiro cada 25 épocas para evitar TDR de Windows)
    const tTrainStart = performance.now();
    for (let e = 0; e < epochs; e++) {
        trainStep();
        if (backendName === "webgl" && m >= 500_000 && (e + 1) % 25 === 0) {
            await tf.nextFrame();
        }
    }
    const finalWeights = await theta.data();
    const totalTrainingMs = performance.now() - tTrainStart;
    const avgEpochMs = totalTrainingMs / epochs;

    // 4. Cálculo de MSE y R2 en CPU para paridad exacta
    let ssRes = 0;
    let ySum = 0;
    for (let i = 0; i < m; i++) ySum += yArray[i];
    const yMean = ySum / m;
    let ssTot = 0;

    for (let i = 0; i < m; i++) {
        let pred = 0;
        const rowOffset = i * d;
        for (let j = 0; j < d; j++) {
            pred += XRowMajor[rowOffset + j] * finalWeights[j];
        }
        const diff = pred - yArray[i];
        ssRes += diff * diff;
        const totDiff = yArray[i] - yMean;
        ssTot += totDiff * totDiff;
    }

    const mse = ssRes / (2 * m);
    const r2 = 1 - ssRes / ssTot;

    // 5. Liberación estricta de memoria en CPU y GPU
    X.dispose();
    y.dispose();
    theta.dispose();
    lrDivM.dispose();
    tf.disposeVariables();

    // Obligar a WebGL a destruir físicamente las texturas en VRAM en lugar de acumularlas en caché
    if (backendName === "webgl" && m >= 100_000) {
        tf.env().set("WEBGL_DELETE_TEXTURE_THRESHOLD", 0);
        await tf.nextFrame();
    }

    return {
        backend: `tfjs-${backendName}`,
        nSamples: m,
        nFeatures: d - 1,
        epochs,
        transferHostToDeviceMs,
        shaderCompileAndWarmupMs,
        totalTrainingMs,
        avgEpochMs,
        mse,
        r2,
    };
}