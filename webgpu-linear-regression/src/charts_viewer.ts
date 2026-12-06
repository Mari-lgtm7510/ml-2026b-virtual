import Chart from "chart.js/auto";

interface BenchmarkRow {
    backend: string;
    n: number;
    d: number;
    avgEpochMs: number;
    mse: number;
}

let chartTimeInstance: Chart | null = null;
let chartSpeedupInstance: Chart | null = null;
let chartMseInstance: Chart | null = null;

function parseCSV(text: string, defaultBackend?: string): BenchmarkRow[] {
    const lines = text.trim().split(/\r?\n/);
    const headers = lines[0].split(",");
    const hasBackendCol = headers[0] === "Backend";

    return lines.slice(1).map((line) => {
        const cols = line.split(",");
        if (hasBackendCol) {
            return {
                backend: cols[0],
                n: Number(cols[1]),
                d: Number(cols[2]),
                avgEpochMs: Number(cols[7]),
                mse: Number(cols[8]),
            };
        } else {
            return {
                backend: defaultBackend || "webgpu-native",
                n: Number(cols[0]),
                d: Number(cols[1]),
                avgEpochMs: Number(cols[6]),
                mse: Number(cols[8]),
            };
        }
    });
}

export function renderAllChartsFromCSVs(nativeCsvText: string, tfjsCsvText: string) {
    const nativeRows = parseCSV(nativeCsvText, "webgpu-native");
    const tfjsRows = parseCSV(tfjsCsvText);

    const filterD = (rows: BenchmarkRow[], backend: string, targetD: number) =>
        rows.filter((r) => r.backend === backend && r.d === targetD).sort((a, b) => a.n - b.n);

    // 1. Gráfica de Rendimiento (ms/época vs N para D=100)
    const natD100 = filterD(nativeRows, "webgpu-native", 100);
    const tfGpuD100 = filterD(tfjsRows, "tfjs-webgpu", 100);
    const tfGlD100 = filterD(tfjsRows, "tfjs-webgl", 100);
    const labelsN = natD100.map((r) => `N = ${r.n.toLocaleString()}`);

    if (chartTimeInstance) chartTimeInstance.destroy();
    chartTimeInstance = new Chart(document.getElementById("chartEpochTime") as HTMLCanvasElement, {
        type: "line",
        data: {
            labels: labelsN,
            datasets: [
                {
                    label: "WebGPU Nativo (WGSL)",
                    data: natD100.map((r) => r.avgEpochMs),
                    borderColor: "#1b9e77",
                    backgroundColor: "#1b9e77",
                    borderWidth: 2.5,
                },
                {
                    label: "TensorFlow.js (WebGPU)",
                    data: tfGpuD100.map((r) => r.avgEpochMs),
                    borderColor: "#d95f02",
                    backgroundColor: "#d95f02",
                    borderWidth: 2,
                },
                {
                    label: "TensorFlow.js (WebGL)",
                    data: tfGlD100.map((r) => r.avgEpochMs),
                    borderColor: "#7570b3",
                    backgroundColor: "#7570b3",
                    borderWidth: 2,
                },
            ],
        },
        options: {
            responsive: true,
            plugins: {
                title: { display: true, text: "Tiempo Promedio por Época (ms) vs. Escala N (D = 100) [Escala Log]" },
            },
            scales: {
                y: { type: "logarithmic", title: { display: true, text: "ms / época (log)" } },
            },
        },
    });

    // 2. Gráfica de Speedup (S = T_ref / T_wgsl para D=100)
    if (chartSpeedupInstance) chartSpeedupInstance.destroy();
    chartSpeedupInstance = new Chart(document.getElementById("chartSpeedup") as HTMLCanvasElement, {
        type: "bar",
        data: {
            labels: labelsN,
            datasets: [
                {
                    label: "Speedup vs. TF.js (WebGPU)",
                    data: natD100.map((r, i) => Number((tfGpuD100[i].avgEpochMs / r.avgEpochMs).toFixed(2))),
                    backgroundColor: "#2b8cbe",
                },
                {
                    label: "Speedup vs. TF.js (WebGL)",
                    data: natD100.map((r, i) => Number((tfGlD100[i].avgEpochMs / r.avgEpochMs).toFixed(2))),
                    backgroundColor: "#e34a33",
                },
            ],
        },
        options: {
            responsive: true,
            plugins: {
                title: { display: true, text: "Factor de Aceleración (Speedup) de WebGPU Nativo (D = 100)" },
            },
            scales: {
                y: { title: { display: true, text: "Speedup (x veces más rápido)" } },
            },
        },
    });

    // 3. Gráfica de Estabilidad Numérica (MSE para D=50)
    const natD50 = filterD(nativeRows, "webgpu-native", 50);
    const tfGpuD50 = filterD(tfjsRows, "tfjs-webgpu", 50);
    const tfGlD50 = filterD(tfjsRows, "tfjs-webgl", 50);

    if (chartMseInstance) chartMseInstance.destroy();
    chartMseInstance = new Chart(document.getElementById("chartMSE") as HTMLCanvasElement, {
        type: "line",
        data: {
            labels: natD50.map((r) => `N = ${r.n.toLocaleString()}`),
            datasets: [
                {
                    label: "WebGPU Nativo (WGSL)",
                    data: natD50.map((r) => r.mse),
                    borderColor: "#1b9e77",
                    borderWidth: 2.5,
                },
                {
                    label: "TensorFlow.js (WebGPU)",
                    data: tfGpuD50.map((r) => r.mse),
                    borderColor: "#d95f02",
                    borderDash: [5, 5],
                    borderWidth: 2,
                },
                {
                    label: "TensorFlow.js (WebGL)",
                    data: tfGlD50.map((r) => r.mse),
                    borderColor: "#7570b3",
                    borderWidth: 2,
                },
            ],
        },
        options: {
            responsive: true,
            plugins: {
                title: { display: true, text: "Estabilidad Numérica fp32: MSE tras 100 Épocas (D = 50)" },
            },
            scales: {
                y: { type: "logarithmic", title: { display: true, text: "MSE (escala log)" } },
            },
        },
    });
}