#!/usr/bin/env python3
"""
fourier_loop.py — Curvas y superficies orgánicas con series de Fourier, en bucle perfecto.

  Curva 3D cerrada (trayectoria de cámara, mechón, órbita) -> keyframes CSV + JSON
      python3 fourier_loop.py curve --preset medio --frames 120 --out camara

  Superficie animada (agua, tela, terreno que respira) -> secuencia OBJ, tileable y en bucle
      python3 fourier_loop.py surface --preset organico --frames 60 --res 96 --out agua

  Armónicos a mano (amplitud, frecuencia y fase de cada uno):
      python3 fourier_loop.py curve --harmonics mis_armonicos.json ...
      curva:      {"x": [[k, amp, fase], ...], "y": [...], "z": [...]}
      superficie: [[kx, ky, m, amp, fase], ...]      (k, m enteros; fase en radianes)

Solo requiere numpy.
"""
import argparse
import json
import os

import numpy as np

TAU = 2 * np.pi

# --------------------------------------------------------------------------
# Variantes. n = nº de armónicos; falloff = p en A_k = amp / k^p
# (más alto = más suave); m_max = velocidad temporal máxima (vueltas por bucle).
# --------------------------------------------------------------------------
PRESETS = {
    "suave":    dict(n=3,  amp=1.0, falloff=2.5, m_max=1, seed=7),
    "medio":    dict(n=6,  amp=1.0, falloff=2.0, m_max=2, seed=7),
    "organico": dict(n=12, amp=1.0, falloff=1.5, m_max=3, seed=7),
}


def sigma(k, n):
    """Factor de Lanczos: sinc(k/(N+1)). Atenúa los armónicos altos -> sin Gibbs ni 'ringing'."""
    return np.sinc(np.asarray(k, float) / (n + 1))  # np.sinc(x) = sin(pi x)/(pi x)


# ==========================================================================
# 1D / curva 3D:  P(t) = sum_k  sigma_k * A_k * cos(2*pi*k*t + phi_k)   (por eje)
# t en [0,1): con k entero, P(0) == P(1) -> la curva cierra sola.
# ==========================================================================
def curve_harmonics(n, amp, falloff, seed, **_):
    rng = np.random.default_rng(seed)
    h = {}
    for axis, scale in (("x", 1.0), ("y", 1.0), ("z", 0.35)):  # z más plano: trayectoria natural
        h[axis] = [[k, scale * amp / k**falloff, rng.uniform(0, TAU)] for k in range(1, n + 1)]
    return h


def eval_curve(h, t, use_sigma=True):
    n = max(int(k) for axis in h.values() for k, _, _ in axis)
    out = []
    for axis in ("x", "y", "z"):
        v = np.zeros_like(t)
        for k, a, phi in h[axis]:
            s = sigma(k, n) if use_sigma else 1.0
            v += s * a * np.cos(TAU * k * t + phi)
        out.append(v)
    return np.stack(out, axis=1)  # (frames, 3)


# ==========================================================================
# 2D / superficie:  h(u,v,tau) = sum_i sigma_i A_i cos(2*pi*(kx_i u + ky_i v) - 2*pi*m_i*tau + phi_i)
# kx, ky enteros -> tileable en u,v;  m entero -> bucle perfecto en tau.
# (3D/volumen: añade kz*w dentro del coseno y desplaza cada vértice por su normal.)
# ==========================================================================
def surface_harmonics(n, amp, falloff, m_max, seed, **_):
    rng = np.random.default_rng(seed)
    h = []
    for j in range(1, n + 1):
        ang = rng.uniform(0, TAU)                      # dirección aleatoria: rompe la rejilla
        kx, ky = int(round(j * np.cos(ang))), int(round(j * np.sin(ang)))
        if kx == 0 and ky == 0:
            kx = 1
        m = int(rng.integers(1, m_max + 1))            # vueltas de fase por bucle (≠ 0)
        h.append([kx, ky, m, amp / j**falloff, rng.uniform(0, TAU)])
    return h


def eval_surface(h, U, V, tau, use_sigma=True):
    n = max(max(abs(kx), abs(ky)) for kx, ky, *_ in h)
    z = np.zeros_like(U)
    for kx, ky, m, a, phi in h:
        s = sigma(np.hypot(kx, ky), n) if use_sigma else 1.0
        z += s * a * np.cos(TAU * (kx * U + ky * V) - TAU * m * tau + phi)
    return z


def write_obj(path, X, Y, Z):
    r = X.shape[0]
    with open(path, "w") as f:
        for x, y, z in zip(X.ravel(), Y.ravel(), Z.ravel()):
            f.write(f"v {x:.5f} {z:.5f} {y:.5f}\n")    # Y arriba (Blender/Unity/Three lo leen igual)
        for i in range(r - 1):
            for j in range(r - 1):
                a = i * r + j + 1
                f.write(f"f {a} {a + 1} {a + r + 1} {a + r}\n")


# ==========================================================================
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=["curve", "surface"])
    p.add_argument("--preset", choices=PRESETS, default="medio")
    p.add_argument("--n", type=int, help="nº de armónicos (sobrescribe el preset)")
    p.add_argument("--harmonics", help="JSON con armónicos a mano")
    p.add_argument("--frames", type=int, default=120)
    p.add_argument("--res", type=int, default=96, help="vértices por lado (superficie)")
    p.add_argument("--size", type=float, default=10.0, help="tamaño en unidades de escena")
    p.add_argument("--no-sigma", action="store_true", help="desactiva la atenuación de Lanczos")
    p.add_argument("--out", default="salida")
    a = p.parse_args()

    cfg = dict(PRESETS[a.preset])
    if a.n:
        cfg["n"] = a.n
    use_sigma = not a.no_sigma
    # El último frame NO repite el primero: frame N == frame 0 -> bucle sin "tirón".
    tau = np.arange(a.frames) / a.frames

    if a.mode == "curve":
        h = json.load(open(a.harmonics)) if a.harmonics else curve_harmonics(**cfg)
        P = eval_curve(h, tau, use_sigma) * a.size / 2
        with open(a.out + ".csv", "w") as f:
            f.write("frame,x,y,z\n")
            for i, (x, y, z) in enumerate(P):
                f.write(f"{i + 1},{x:.5f},{y:.5f},{z:.5f}\n")
        json.dump({"harmonics": h, "keyframes": P.round(5).tolist()}, open(a.out + ".json", "w"), indent=1)
        gap = np.linalg.norm(eval_curve(h, np.array([1.0]), use_sigma) - eval_curve(h, np.array([0.0]), use_sigma))
        print(f"{len(P)} keyframes -> {a.out}.csv / .json   (cierre: |P(1)-P(0)| = {gap:.2e})")
    else:
        h = json.load(open(a.harmonics)) if a.harmonics else surface_harmonics(**cfg)
        kmax = max(max(abs(kx), abs(ky)) for kx, ky, *_ in h)
        mmax = max(abs(m) for _, _, m, *_ in h)
        if kmax > a.res / 4:
            print(f"AVISO aliasing espacial: k={kmax} > res/4={a.res / 4:.0f}. Sube --res o baja --n.")
        if mmax > a.frames / 4:
            print(f"AVISO aliasing temporal: m={mmax} > frames/4. Sube --frames.")
        u = np.linspace(0, 1, a.res)                   # incluye el borde: el plano se puede repetir
        U, V = np.meshgrid(u, u, indexing="ij")
        os.makedirs(a.out, exist_ok=True)
        for i, t in enumerate(tau):
            Z = eval_surface(h, U, V, t, use_sigma) * a.size * 0.05
            write_obj(os.path.join(a.out, f"frame_{i + 1:04d}.obj"), U * a.size, V * a.size, Z)
        json.dump(h, open(os.path.join(a.out, "harmonics.json"), "w"))
        e = np.abs(eval_surface(h, U, V, 1.0, use_sigma) - eval_surface(h, U, V, 0.0, use_sigma)).max()
        print(f"{a.frames} OBJ -> {a.out}/   (cierre temporal: {e:.2e}, borde u=0 vs u=1: "
              f"{np.abs(eval_surface(h, U, V, 0)[0] - eval_surface(h, U, V, 0)[-1]).max():.2e})")


if __name__ == "__main__":
    main()
