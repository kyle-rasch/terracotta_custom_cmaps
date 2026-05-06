import numpy as np

def hex_to_rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i+2], 16) for i in (0,2,4)], dtype=float)

def build_rgba(stops, n=255):
    xs = np.array([s[0] for s in stops], dtype=float)
    cols = np.array([hex_to_rgb(s[1]) for s in stops], dtype=float)  # Nx3
    x = np.linspace(0, 1, n)
    out = np.zeros((n,4), dtype=np.uint8)
    for c in range(3):
        out[:,c] = np.clip(np.interp(x, xs, cols[:,c]), 0, 255).astype(np.uint8)
    out[:,3] = 255
    return out

t2m = [
    (0.00, "#E5D9F7"), (0.05, "#845EC2"), (0.15, "#283593"), (0.30, "#1E88E5"),
    (0.40, "#BBDEFB"), (0.50, "#F7F7F7"), (0.60, "#F6C57A"), (0.72, "#F47C20"),
    (0.85, "#C62828"), (0.95, "#E91E63"), (1.00, "#3A0000"),
]
pr = [
    (0.00, "#4B2E1F"), (0.15, "#A8322E"), (0.24, "#FF7300"), (0.32, "#BB9B13"),
    (0.39, "#FFE042"), (0.45, "#FFF9B1"), (0.50, "#FFFFFF"), (0.55, "#D9F2D3"),
    (0.61, "#7BD37F"), (0.68, "#2F9E44"), (0.76, "#1F7A6D"), (0.85, "#0B4F6C"),
    (1.00, "#FF80CB"),
]
ws = [
    (0.00, "#000018"), (0.09, "#02026B"), (0.22, "#3639FF"), (0.35, "#968CFF"),
    (0.50, "#FFFFFF"), (0.65, "#FBB4FF"), (0.78, "#FFD700"), (0.88, "#E03E00"),
    (1.00, "#BE0032"),
]

np.save("cmaps/planette_t2m_anom_rgba.npy", build_rgba(t2m))
np.save("cmaps/planette_pr_anom_rgba.npy", build_rgba(pr))
np.save("cmaps/planette_ws10m_anom_rgba.npy", build_rgba(ws))
print("wrote custom cmaps")
