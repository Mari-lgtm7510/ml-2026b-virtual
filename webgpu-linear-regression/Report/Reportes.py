import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# Obtiene la carpeta exacta donde está guardado Reportes.py
carpeta_report = os.path.dirname(os.path.abspath(__file__))

df_nat = pd.read_csv(os.path.join(carpeta_report, "webgpu_native_benchmark.csv"))
df_nat["Backend"] = "WebGPU Nativo (WGSL)"

df_tf = pd.read_csv(os.path.join(carpeta_report, "tfjs_baseline_benchmark.csv"))
df_tf["Backend"] = df_tf["Backend"].replace({
    "tfjs-webgpu": "TensorFlow.js (WebGPU)",
    "tfjs-webgl": "TensorFlow.js (WebGL)"
})

df = pd.concat([df_nat, df_tf], ignore_index=True)

plt.rcParams.update({"font.size": 11, "figure.dpi": 300})

# ---------------------------------------------------------
# GRÁFICA 1: Tiempo por Época (ms) vs. Número de Registros (N) para D=100
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
sub_d100 = df[df["D"] == 100]

markers = {"WebGPU Nativo (WGSL)": "o", "TensorFlow.js (WebGPU)": "s", "TensorFlow.js (WebGL)": "^"}
colors = {"WebGPU Nativo (WGSL)": "#1b9e77", "TensorFlow.js (WebGPU)": "#d95f02", "TensorFlow.js (WebGL)": "#7570b3"}

for backend, grp in sub_d100.groupby("Backend"):
    grp = grp.sort_values("N")
    ax.plot(grp["N"], grp["AvgEpoch_ms"], marker=markers[backend], color=colors[backend],
            linewidth=2, markersize=7, label=backend)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Número de Instancias ($N$) [escala log]")
ax.set_ylabel("Tiempo Promedio por Época (ms) [escala log]")
ax.set_title("Rendimiento de Cómputo por Época vs. Tamaño del Dataset ($D=100$)")
ax.grid(True, which="both", linestyle="--", alpha=0.5)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(carpeta_report, "fig1_rendimiento_ms_vs_N.png"), dpi=300)
plt.close()

# ---------------------------------------------------------
# GRÁFICA 2: Factor de Aceleración (Speedup S = T_ref / T_webgpu)
# ---------------------------------------------------------
piv = df.pivot(index=["N", "D"], columns="Backend", values="AvgEpoch_ms").reset_index()
piv_d100 = piv[piv["D"] == 100].sort_values("N")

x = np.arange(len(piv_d100))
width = 0.35

fig, ax = plt.subplots(figsize=(7, 4.5))
s_webgpu = piv_d100["TensorFlow.js (WebGPU)"] / piv_d100["WebGPU Nativo (WGSL)"]
s_webgl = piv_d100["TensorFlow.js (WebGL)"] / piv_d100["WebGPU Nativo (WGSL)"]

rects1 = ax.bar(x - width/2, s_webgpu, width, label="vs. TF.js (WebGPU)", color="#2b8cbe")
rects2 = ax.bar(x + width/2, s_webgl, width, label="vs. TF.js (WebGL)", color="#e34a33")

ax.axhline(1.0, color="black", linestyle=":", linewidth=1, label="Línea base (1.0x)")
ax.set_xticks(x)
ax.set_xticklabels([f"$10^{int(np.log10(n))}$" for n in piv_d100["N"]])
ax.set_xlabel("Número de Instancias ($N$) con $D=100$")
ax.set_ylabel("Speedup ($S = T_{baseline} / T_{WGSL}$)")
ax.set_title("Aceleración Alcanzada por WebGPU Nativo (WGSL)")
ax.bar_label(rects1, fmt="%.2fx", padding=3, fontsize=9)
ax.bar_label(rects2, fmt="%.2fx", padding=3, fontsize=9)
ax.legend()
ax.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()
plt.savefig(os.path.join(carpeta_report, "fig2_speedup_comparativo.png"), dpi=300)
plt.close()

# ---------------------------------------------------------
# GRÁFICA 3: Estabilidad Numérica (MSE por Escala N, D=50)
# ---------------------------------------------------------
fig, ax = plt.subplots(figsize=(7, 4.5))
sub_d50 = df[df["D"] == 50]

for backend, grp in sub_d50.groupby("Backend"):
    grp = grp.sort_values("N")
    ax.plot(grp["N"], grp["MSE"], marker=markers[backend], color=colors[backend],
            linewidth=2, markersize=7, label=backend)

ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Número de Instancias ($N$)")
ax.set_ylabel("Error Cuadrático Medio (MSE) tras 100 Épocas")
ax.set_title("Precisión Numérica fp32 y Estabilidad de Convergencia ($D=50$)")
ax.grid(True, which="both", linestyle="--", alpha=0.5)
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(carpeta_report, "fig3_estabilidad_mse.png"), dpi=300)
plt.close()

print("¡Gráficas generadas correctamente en la carpeta Report!")