import { WebGPULinearRegression, BenchmarkMetrics } from "./webgpu_linreg";
import { runTFJSBenchmarkForConfig, TFJSBenchmarkMetrics } from "./tfjs_benchmark";
import { renderAllChartsFromCSVs } from "./charts_viewer";
import shaderCode from "./shaders.wgsl?raw";

// Variables globales para guardar los CSV en memoria y graficar al instante
let lastNativeCsv: string | null = null;
let lastTfjsCsv: string | null = null;

// Generador pseudoaleatorio determinista (Mulberry32) para reproducibilidad exacta
function mulberry32(seed: number) {
    return function () {
        let t = (seed += 0x6d2b79f5);
        t = Math.imul(t ^ (t >>> 15), t | 1);
        t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
        return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
}

function generateSyntheticDataset(m: number, dFeatures: number, seed = 42) {
    const rand = mulberry32(seed);
    const d = dFeatures + 1; // +1 para el término de sesgo (bias)
    const XColMajor = new Float32Array(m * d);
    const y = new Float32Array(m);

    // Pesos reales conocidos
    const trueWeights = new Float32Array(d);
    for (let j = 0; j < d; j++) {
        trueWeights[j] = (rand() - 0.5) * 4.0;
    }

    // Columna 0 = 1.0 (bias)
    for (let i = 0; i < m; i++) {
        XColMajor[i] = 1.0;
    }

    // Resto de columnas en rango [-1, 1]
    for (let j = 1; j < d; j++) {
        const offset = j * m;
        for (let i = 0; i < m; i++) {
            XColMajor[offset + i] = rand() * 2.0 - 1.0;
        }
    }

    // Calcular y = X * trueWeights + ruido gaussiano leve
    for (let i = 0; i < m; i++) {
        let val = 0;
        for (let j = 0; j < d; j++) {
            val += XColMajor[j * m + i] * trueWeights[j];
        }
        const noise = (rand() - 0.5) * 0.1;
        y[i] = val + noise;
    }

    return { XColMajor, y, d };
}

// Convierte Column-Major a Row-Major para TensorFlow.js
function colToRowMajor(XCol: Float32Array, m: number, d: number): Float32Array {
    const XRow = new Float32Array(m * d);
    for (let i = 0; i < m; i++) {
        for (let j = 0; j < d; j++) {
            XRow[i * d + j] = XCol[j * m + i];
        }
    }
    return XRow;
}

// Construye la cadena CSV para los resultados de WebGPU Nativo
function buildNativeCsv(results: BenchmarkMetrics[]): string {
    const csvHeader = "N,D,Epochs,H2D_ms,Warmup_ms,TotalTrain_ms,AvgEpoch_ms,D2H_ms,MSE,R2\n";
    const csvRows = results
        .map(
            (r) =>
                `${r.nSamples},${r.nFeatures - 1},${r.epochs},` +
                `${r.transferHostToDeviceMs.toFixed(4)},${r.shaderCompileAndWarmupMs.toFixed(4)},` +
                `${r.totalTrainingMs.toFixed(4)},${r.avgEpochMs.toFixed(6)},` +
                `${r.transferDeviceToHostMs.toFixed(4)},${r.mse.toFixed(6)},${r.r2.toFixed(6)}`
        )
        .join("\n");
    return csvHeader + csvRows;
}

// Construye la cadena CSV para los resultados de TensorFlow.js
function buildTfjsCsv(results: TFJSBenchmarkMetrics[]): string {
    const csvHeader = "Backend,N,D,Epochs,H2D_ms,Warmup_ms,TotalTrain_ms,AvgEpoch_ms,MSE,R2\n";
    const csvRows = results
        .map(
            (r) =>
                `${r.backend},${r.nSamples},${r.nFeatures},${r.epochs},` +
                `${r.transferHostToDeviceMs.toFixed(4)},${r.shaderCompileAndWarmupMs.toFixed(4)},` +
                `${r.totalTrainingMs.toFixed(4)},${r.avgEpochMs.toFixed(6)},` +
                `${r.mse.toFixed(6)},${r.r2.toFixed(6)}`
        )
        .join("\n");
    return csvHeader + csvRows;
}

// Dispara la descarga automática Y crea un botón manual visible de respaldo
function triggerDownloadAndLink(filename: string, csvContent: string, linkId: string, bgColor: string) {
    const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);

    // 1. Intento de descarga automática
    const autoLink = document.createElement("a");
    autoLink.href = url;
    autoLink.download = filename;
    document.body.appendChild(autoLink);
    autoLink.click();
    document.body.removeChild(autoLink);

    // 2. Enlace manual visible en el panel de controles
    const existing = document.getElementById(linkId);
    if (existing) existing.remove();

    const manualLink = document.createElement("a");
    manualLink.id = linkId;
    manualLink.href = url;
    manualLink.download = filename;
    manualLink.textContent = `⬇ Descargar ${filename}`;
    manualLink.style.cssText = `display: inline-block; margin-top: 10px; margin-right: 10px; padding: 8px 14px; background: ${bgColor}; color: white; text-decoration: none; border-radius: 4px; font-weight: bold;`;
    
    const controlsContainer = document.querySelector(".controls") || document.body;
    controlsContainer.appendChild(manualLink);
}

// Permite que el navegador repinte la consola y el Garbage Collector actúe
const yieldToUI = (ms = 30) => new Promise((resolve) => setTimeout(resolve, ms));

// 1. Suite de Benchmarks: WebGPU Nativo (WGSL)
async function runBenchmarkSuite() {
    const logEl = document.getElementById("log")!;
    const log = (msg: string) => {
        console.log(msg);
        logEl.textContent += msg + "\n";
        logEl.scrollTop = logEl.scrollHeight;
    };

    try {
        const model = new WebGPULinearRegression();
        await model.init(shaderCode);
        log("=== WebGPU Nativo (WGSL) inicializado correctamente ===\n");

        const sampleSizes = [1_000, 10_000, 100_000, 1_000_000];
        const featureSizes = [2, 10, 50, 100];
        const epochs = 100;
        const alpha = 0.05;

        const results: BenchmarkMetrics[] = [];

        for (const n of sampleSizes) {
            for (const f of featureSizes) {
                log(`Ejecutando WGSL N=${n}, D=${f}...`);
                await yieldToUI(20);

                let dataset: { XColMajor: Float32Array; y: Float32Array; d: number } | null =
                    generateSyntheticDataset(n, f, 42);

                const metrics = await model.fit(dataset.XColMajor, dataset.y, n, dataset.d, alpha, epochs);
                results.push(metrics);

                // Liberar arreglos inmediatamente para el Garbage Collector
                dataset = null;

                log(
                    `  -> Epoch: ${metrics.avgEpochMs.toFixed(4)} ms | ` +
                    `H2D: ${metrics.transferHostToDeviceMs.toFixed(2)} ms | ` +
                    `Warmup: ${metrics.shaderCompileAndWarmupMs.toFixed(2)} ms | ` +
                    `MSE: ${metrics.mse.toFixed(6)} | R2: ${metrics.r2.toFixed(4)}`
                );
            }
        }

        lastNativeCsv = buildNativeCsv(results);
        localStorage.setItem("native_backup_csv", lastNativeCsv);
        triggerDownloadAndLink("webgpu_native_benchmark.csv", lastNativeCsv, "linkNativeCsv", "#1b9e77");
        log("\n¡Listo! Archivo webgpu_native_benchmark.csv generado y listo para descargar.\n");

        if (lastNativeCsv && lastTfjsCsv) {
            renderAllChartsFromCSVs(lastNativeCsv, lastTfjsCsv);
            log("Gráficas comparativas actualizadas en pantalla.\n");
        }
    } catch (err) {
        log(`ERROR en WebGPU Nativo: ${(err as Error).message}`);
    }
}

// 2. Suite de Benchmarks: Baseline TensorFlow.js (WebGPU y WebGL)
async function runTFJSSuite() {
    const logEl = document.getElementById("log")!;
    const log = (msg: string) => {
        console.log(msg);
        logEl.textContent += msg + "\n";
        logEl.scrollTop = logEl.scrollHeight;
    };

    try {
        const sampleSizes = [1_000, 10_000, 100_000, 1_000_000];
        const featureSizes = [2, 10, 50, 100];
        const epochs = 100;
        const alpha = 0.05;
        const backends: ("webgpu" | "webgl")[] = ["webgpu", "webgl"];
        const results: TFJSBenchmarkMetrics[] = [];

        for (const backend of backends) {
            log(`\n=== Iniciando TensorFlow.js (${backend.toUpperCase()}) ===`);
            // Pausa para permitir que el navegador libere memoria GPU del backend anterior
            await yieldToUI(250);

            for (const n of sampleSizes) {
                for (const f of featureSizes) {
                    log(`Ejecutando TF.js [${backend}] N=${n}, D=${f}...`);
                    await yieldToUI(n >= 100_000 ? 100 : 25);

                    let dataset: { XColMajor: Float32Array; y: Float32Array; d: number } | null =
                        generateSyntheticDataset(n, f, 42);
                    let XRowMajor: Float32Array | null = colToRowMajor(dataset.XColMajor, n, dataset.d);

                    const metrics = await runTFJSBenchmarkForConfig(
                        backend,
                        XRowMajor,
                        dataset.y,
                        n,
                        dataset.d,
                        alpha,
                        epochs
                    );
                    results.push(metrics);

                    // Liberar arreglos tipados grandes inmediatamente para evitar saturación de RAM
                    dataset = null;
                    XRowMajor = null;

                    // Guardar respaldo incremental en localStorage
                    localStorage.setItem("tfjs_backup_csv", buildTfjsCsv(results));

                    log(
                        `  -> Epoch: ${metrics.avgEpochMs.toFixed(4)} ms | ` +
                        `H2D: ${metrics.transferHostToDeviceMs.toFixed(2)} ms | ` +
                        `MSE: ${metrics.mse.toFixed(6)} | R2: ${metrics.r2.toFixed(4)}`
                    );
                }
            }

            // Respaldo descargable tras completar cada backend
            const partialCsv = buildTfjsCsv(results);
            triggerDownloadAndLink(
                `tfjs_${backend}_parcial.csv`,
                partialCsv,
                `linkTfjs_${backend}`,
                "#7570b3"
            );
            log(`\nRespaldo parcial tfjs_${backend}_parcial.csv generado.\n`);
        }

        lastTfjsCsv = buildTfjsCsv(results);
        triggerDownloadAndLink("tfjs_baseline_benchmark.csv", lastTfjsCsv, "linkTfjsCsv", "#d95f02");
        log("\n¡Listo! Archivo tfjs_baseline_benchmark.csv generado y listo para descargar.\n");

        if (lastNativeCsv && lastTfjsCsv) {
            renderAllChartsFromCSVs(lastNativeCsv, lastTfjsCsv);
            log("Gráficas comparativas generadas automáticamente en pantalla.\n");
        }
    } catch (err) {
        log(`ERROR en TensorFlow.js: ${(err as Error).message}`);
    }
}

// Eventos de botones
document.getElementById("runBtn")?.addEventListener("click", runBenchmarkSuite);
document.getElementById("runTfBtn")?.addEventListener("click", runTFJSSuite);

document.getElementById("plotBtn")?.addEventListener("click", async () => {
    const fileNatInput = document.getElementById("fileNative") as HTMLInputElement;
    const fileTfInput = document.getElementById("fileTfjs") as HTMLInputElement;

    if (!fileNatInput.files?.[0] || !fileTfInput.files?.[0]) {
        alert("Selecciona ambos archivos CSV (webgpu_native_benchmark.csv y tfjs_baseline_benchmark.csv).");
        return;
    }

    const nativeText = await fileNatInput.files[0].text();
    const tfjsText = await fileTfInput.files[0].text();
    renderAllChartsFromCSVs(nativeText, tfjsText);
});
