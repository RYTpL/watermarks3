"""
Лабораторная работа 3 — Исследование стойкости СВИ к искажениям
Вариант 16:
  Искажение 1: CyclicShift  (доля сдвига r: 0.1 → 0.9, Δ=0.1)
  Искажение 2: RotRest       (угол φ: 0 → 42°, Δ=7°)
  Искажение 3: Median        (размер окна M: 3 → 15, Δ=2)
  Искажение 4: WhNoise       (дисперсия Dξ: 400 → 1000, Δ=100)
  Доп. исследование: Beta: Laplace — сравнить стойкость базовой СВИ
                     и СВИ с Лапласовым взвешиванием
"""

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy.ndimage import median_filter, rotate
from scipy.signal import convolve2d
import os
import sys

# ══════════════════════════════════════════════════════════════
#  Утилиты (из ЛР 2)
# ══════════════════════════════════════════════════════════════

def load_image(path: str) -> np.ndarray:
    img = Image.open(path).convert("L")
    return np.array(img, dtype=np.float64)

def save_image(arr: np.ndarray, path: str):
    clipped = np.clip(np.round(arr), 0, 255).astype(np.uint8)
    Image.fromarray(clipped).save(path)

def psnr(original: np.ndarray, distorted: np.ndarray) -> float:
    mse = np.mean((original - distorted) ** 2)
    if mse == 0:
        return float("inf")
    return 10 * np.log10(255.0 ** 2 / mse)

def normalized_correlation(a: np.ndarray, b: np.ndarray) -> float:
    num = np.dot(a.ravel(), b.ravel())
    den = np.linalg.norm(a) * np.linalg.norm(b)
    return float(num / den) if den != 0 else 0.0


# ══════════════════════════════════════════════════════════════
#  ДПФ и зоны (из ЛР 2)
# ══════════════════════════════════════════════════════════════

def dft_forward(image: np.ndarray):
    F = np.fft.fft2(image)
    F_shifted = np.fft.fftshift(F)
    return np.abs(F_shifted), np.angle(F_shifted)

def dft_inverse(magnitude: np.ndarray, phase: np.ndarray) -> np.ndarray:
    F_shifted = magnitude * np.exp(1j * phase)
    F = np.fft.ifftshift(F_shifted)
    return np.fft.ifft2(F).real

def get_zone_mask_L(shape) -> np.ndarray:
    H, W = shape
    h4, w4 = H // 4, W // 4
    mask = np.zeros(shape, dtype=bool)
    mask[:h4, :w4]   = True
    mask[:h4, 3*w4:] = True
    mask[3*h4:, :w4] = True
    mask[3*h4:, 3*w4:] = True
    return mask

def select_indices(shape, mask):
    indices_L = np.argwhere(mask)
    cx, cy = np.array(shape) / 2
    dist = np.sqrt((indices_L[:, 0] - cx)**2 + (indices_L[:, 1] - cy)**2)
    order = np.argsort(dist)
    n = len(indices_L) // 2
    return indices_L[order[:n]]

def generate_watermark(length: int, seed: int = 42) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal(length)


# ══════════════════════════════════════════════════════════════
#  Встраивание и детектирование — БАЗОВАЯ СВИ
# ══════════════════════════════════════════════════════════════

def embed(image: np.ndarray, alpha: float, seed: int = 42):
    """Мультипликативное встраивание в модуль ДПФ, зона L, 1/2 коэф."""
    magnitude, phase = dft_forward(image)
    mask = get_zone_mask_L(image.shape)
    selected = select_indices(image.shape, mask)
    omega = generate_watermark(len(selected), seed)

    mag_new = magnitude.copy()
    for i, (r, c) in enumerate(selected):
        mag_new[r, c] = magnitude[r, c] * (1.0 + alpha * omega[i])

    stego = np.clip(dft_inverse(mag_new, phase), 0, 255)
    return stego, omega, selected, magnitude, phase

def detect(stego: np.ndarray, mag_orig: np.ndarray,
           selected: np.ndarray, omega: np.ndarray) -> float:
    """Неслепое детектирование → ρ."""
    mag_stego, _ = dft_forward(stego)
    omega_hat = np.zeros(len(selected))
    for i, (r, c) in enumerate(selected):
        f0 = mag_orig[r, c]
        omega_hat[i] = (mag_stego[r, c] - f0) / f0 if f0 != 0 else 0.0
    return normalized_correlation(omega, omega_hat)


# ══════════════════════════════════════════════════════════════
#  Встраивание — Beta: Laplace
# ══════════════════════════════════════════════════════════════

def laplace_texture(image: np.ndarray) -> np.ndarray:
    kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=np.float64)
    return convolve2d(image, kernel, mode='same', boundary='symm')

def embed_laplace(image: np.ndarray, alpha: float, seed: int = 42):
    """Beta: Laplace — alpha взвешивается по текстурированности."""
    magnitude, phase = dft_forward(image)
    mask = get_zone_mask_L(image.shape)
    selected = select_indices(image.shape, mask)
    omega = generate_watermark(len(selected), seed)

    lap = np.abs(laplace_texture(image))
    lap_max = lap.max()
    texture = lap / lap_max if lap_max != 0 else np.ones_like(lap)
    texture_mean = texture.mean()

    mag_new = magnitude.copy()
    for i, (r, c) in enumerate(selected):
        beta_k = alpha * texture_mean
        mag_new[r, c] = magnitude[r, c] * (1.0 + beta_k * omega[i])

    stego = np.clip(dft_inverse(mag_new, phase), 0, 255)
    return stego, omega, selected, magnitude, phase


# ══════════════════════════════════════════════════════════════
#  Искажения носителя
# ══════════════════════════════════════════════════════════════

def distort_cyclic_shift(img: np.ndarray, r: float) -> np.ndarray:
    """
    CyclicShift: циклический сдвиг на долю r по вертикали и горизонтали.
    C̃(n1, n2) = C((n1 + floor(r*N1)) mod N1, (n2 + floor(r*N2)) mod N2)
    """
    N1, N2 = img.shape
    shift1 = int(np.floor(r * N1))
    shift2 = int(np.floor(r * N2))
    return np.roll(np.roll(img, shift1, axis=0), shift2, axis=1)

def distort_rotrest(img: np.ndarray, phi: float) -> np.ndarray:
    """
    RotRest: поворот на угол phi с расширением (без обрезки углов),
    затем обратный поворот на -phi и обрезка/паддинг до исходного размера.
    """
    H, W = img.shape
    # Поворот с expand=True чтобы не обрезать углы
    pil = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
    rotated_big = pil.rotate(phi, expand=True, resample=Image.BICUBIC)
    # Обратный поворот
    restored = rotated_big.rotate(-phi, expand=True, resample=Image.BICUBIC)
    # Центральная обрезка до исходного размера
    rW, rH = restored.size
    left = (rW - W) // 2
    top  = (rH - H) // 2
    cropped = restored.crop((left, top, left + W, top + H))
    return np.array(cropped, dtype=np.float64)

def distort_median(img: np.ndarray, M: int) -> np.ndarray:
    """
    Median: медианная фильтрация квадратным окном M×M.
    """
    arr_uint8 = np.clip(np.round(img), 0, 255).astype(np.uint8)
    filtered = median_filter(arr_uint8, size=M)
    return filtered.astype(np.float64)

def distort_whnoise(img: np.ndarray, D: float, seed: int = 0) -> np.ndarray:
    """
    WhNoise: добавление гауссовского шума с дисперсией D.
    C̃(n1,n2) = C(n1,n2) + ξ(n1,n2), где ξ ~ N(0, D)
    """
    rng = np.random.default_rng(seed)
    noise = rng.normal(0, np.sqrt(D), img.shape)
    return np.clip(img + noise, 0, 255)


# ══════════════════════════════════════════════════════════════
#  Параметры искажений (из таблицы задания)
# ══════════════════════════════════════════════════════════════

DISTORTIONS = {
    "CyclicShift": {
        "params": np.arange(0.1, 0.91, 0.1),
        "label": "Доля сдвига r",
        "fn": distort_cyclic_shift,
    },
    "RotRest": {
        "params": np.arange(0, 43, 7, dtype=float),
        "label": "Угол поворота φ, °",
        "fn": distort_rotrest,
    },
    "Median": {
        "params": np.arange(3, 16, 2, dtype=int),
        "label": "Размер окна M",
        "fn": distort_median,
    },
    "WhNoise": {
        "params": np.arange(400, 1001, 100, dtype=float),
        "label": "Дисперсия шума Dξ",
        "fn": distort_whnoise,
    },
}


# ══════════════════════════════════════════════════════════════
#  Основная логика исследования стойкости
# ══════════════════════════════════════════════════════════════

def run_robustness(stego: np.ndarray, original: np.ndarray,
                   mag_orig: np.ndarray, selected: np.ndarray,
                   omega: np.ndarray, distortion_name: str) -> tuple:
    """
    Прогоняем одно искажение по всем значениям параметра.
    Возвращает (params, rho_list, psnr_list).
    """
    info = DISTORTIONS[distortion_name]
    params = info["params"]
    fn = info["fn"]

    rho_list  = []
    psnr_list = []

    for p in params:
        distorted = fn(stego, p)
        rho  = detect(distorted, mag_orig, selected, omega)
        p_val = psnr(original, distorted)
        rho_list.append(rho)
        psnr_list.append(p_val)
        print(f"  {distortion_name:12s}  param={p:7.3f}  ρ={rho:.4f}  PSNR={p_val:.1f} дБ")

    return np.array(params), np.array(rho_list), np.array(psnr_list)


# ══════════════════════════════════════════════════════════════
#  Графики результатов
# ══════════════════════════════════════════════════════════════

DARK_BG   = "#0f0f1a"
PANEL_BG  = "#1a1a2e"
CLR_BASE  = "#4fc3f7"   # голубой — базовая СВИ
CLR_LAP   = "#ce93d8"   # фиолетовый — Laplace
CLR_PSNR  = "#80cbc4"   # бирюзовый — PSNR


def _style_ax(ax, title):
    ax.set_facecolor(PANEL_BG)
    ax.set_title(title, color="#e0e0ff", fontsize=9, pad=5)
    ax.tick_params(colors="#888", labelsize=7)
    for sp in ax.spines.values():
        sp.set_edgecolor("#333")
    ax.grid(alpha=0.15, color="#555")


def plot_distortion(ax_rho, ax_psnr,
                    params, rho_base, rho_lap, psnr_vals,
                    x_label, title):
    """Два subplot: ρ(param) и PSNR(param)."""
    ax_rho.plot(params, rho_base, color=CLR_BASE,  lw=1.8,
                marker="o", ms=4, label="Базовая СВИ")
    ax_rho.plot(params, rho_lap,  color=CLR_LAP,   lw=1.8,
                marker="s", ms=4, ls="--", label="Beta: Laplace")
    ax_rho.axhline(0, color="#555", lw=0.8, ls=":")
    ax_rho.set_ylabel("ρ", color="#e0e0ff", fontsize=8)
    ax_rho.set_xlabel(x_label, color="#888", fontsize=7)
    ax_rho.legend(fontsize=7, facecolor=PANEL_BG, edgecolor="#444",
                  labelcolor="white")
    ax_rho.set_ylim(-0.1, 1.05)
    _style_ax(ax_rho, title + " — ρ(param)")

    ax_psnr.plot(params, psnr_vals, color=CLR_PSNR, lw=1.8,
                 marker="D", ms=4)
    ax_psnr.set_ylabel("PSNR, дБ", color="#e0e0ff", fontsize=8)
    ax_psnr.set_xlabel(x_label, color="#888", fontsize=7)
    _style_ax(ax_psnr, title + " — PSNR носителя после искажения")


def save_all_plots(results: dict, output_dir: str):
    """
    results = {
        distortion_name: {
            'params': ..., 'rho_base': ..., 'rho_lap': ..., 'psnr': ...
        }
    }
    """
    names = list(results.keys())
    n = len(names)  # 4 искажения

    fig = plt.figure(figsize=(18, 5 * n))
    fig.patch.set_facecolor(DARK_BG)
    gs = gridspec.GridSpec(n, 2, figure=fig, hspace=0.55, wspace=0.35)

    for i, name in enumerate(names):
        d = results[name]
        info = DISTORTIONS[name]
        ax_rho  = fig.add_subplot(gs[i, 0])
        ax_psnr = fig.add_subplot(gs[i, 1])
        plot_distortion(
            ax_rho, ax_psnr,
            d["params"], d["rho_base"], d["rho_lap"], d["psnr"],
            info["label"], name
        )

    fig.suptitle(
        "ЛР 3 — Вариант 16: Стойкость СВИ к искажениям\n"
        "CyclicShift | RotRest | Median | WhNoise  ·  сравнение Базовая vs Beta:Laplace",
        color="#e0e0ff", fontsize=11, fontweight="bold", y=0.995
    )

    out_path = os.path.join(output_dir, "lab3_robustness.png")
    plt.savefig(out_path, dpi=130, bbox_inches="tight",
                facecolor=fig.get_facecolor())
    plt.close()
    print(f"\n[График] Сохранён: {out_path}")
    return out_path


def save_individual_plots(results: dict, output_dir: str):
    """Отдельный файл на каждое искажение (удобно для отчёта)."""
    paths = []
    for name, d in results.items():
        info = DISTORTIONS[name]

        fig, (ax_rho, ax_psnr) = plt.subplots(1, 2, figsize=(12, 4))
        fig.patch.set_facecolor(DARK_BG)

        plot_distortion(
            ax_rho, ax_psnr,
            d["params"], d["rho_base"], d["rho_lap"], d["psnr"],
            info["label"], name
        )
        fig.suptitle(
            f"ЛР 3 — {name}: стойкость СВИ",
            color="#e0e0ff", fontsize=10, y=1.01
        )

        path = os.path.join(output_dir, f"lab3_{name.lower()}.png")
        plt.savefig(path, dpi=130, bbox_inches="tight",
                    facecolor=fig.get_facecolor())
        plt.close()
        paths.append(path)
        print(f"  Сохранён: {path}")
    return paths


# ══════════════════════════════════════════════════════════════
#  Главная функция
# ══════════════════════════════════════════════════════════════

def run(image_path: str, alpha: float = None,
        seed: int = 42, output_dir: str = "lab3_output"):
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 65)
    print("  ЛР 3 — Вариант 16: Исследование стойкости СВИ")
    print("  Искажения: CyclicShift · RotRest · Median · WhNoise")
    print("  Доп.: Beta: Laplace")
    print("=" * 65)

    # ── Загрузка ────────────────────────────────────────────
    print(f"\n[1] Загрузка: {image_path}")
    image = load_image(image_path)
    print(f"    Размер: {image.shape}")

    # ── Подбор alpha ─────────────────────────────────────────
    if alpha is None:
        print("\n[2] Автоподбор alpha (PSNR > 30 дБ, макс. ρ)...")
        best_alpha, best_rho, best_psnr = None, -1, 0
        for a in np.linspace(1e-4, 5.0, 200):
            st, om, sel, mg, ph = embed(image, a, seed)
            p = psnr(image, st)
            rh = detect(st, mg, sel, om)
            if p > 30.0 and rh > best_rho:
                best_alpha, best_rho, best_psnr = a, rh, p
        if best_alpha is None:
            best_alpha = 0.5
        alpha = best_alpha
        print(f"    alpha* = {alpha:.4f}  PSNR = {best_psnr:.2f} дБ  ρ = {best_rho:.4f}")
    else:
        print(f"\n[2] Используем alpha = {alpha}")

    # ── Встраивание: базовая СВИ ─────────────────────────────
    print("\n[3] Встраивание (базовая СВИ)...")
    stego_base, omega, selected, mag_orig, phase_orig = embed(image, alpha, seed)
    p_stego = psnr(image, stego_base)
    rho_clean = detect(stego_base, mag_orig, selected, omega)
    print(f"    PSNR = {p_stego:.2f} дБ  |  ρ (без искажений) = {rho_clean:.4f}")
    save_image(stego_base, os.path.join(output_dir, "stego_base.png"))

    # ── Встраивание: Beta: Laplace ───────────────────────────
    print("\n[4] Встраивание (Beta: Laplace)...")
    stego_lap, omega_lap, sel_lap, mag_lap, _ = embed_laplace(image, alpha, seed)
    p_stego_lap = psnr(image, stego_lap)
    rho_clean_lap = detect(stego_lap, mag_lap, sel_lap, omega_lap)
    print(f"    PSNR = {p_stego_lap:.2f} дБ  |  ρ (без искажений) = {rho_clean_lap:.4f}")
    save_image(stego_lap, os.path.join(output_dir, "stego_laplace.png"))

    # ── Исследование стойкости ───────────────────────────────
    results = {}

    for dist_name in ["CyclicShift", "RotRest", "Median", "WhNoise"]:
        print(f"\n[Искажение] {dist_name}")
        print("  --- Базовая СВИ ---")
        params, rho_base, psnr_base = run_robustness(
            stego_base, stego_base, mag_orig, selected, omega, dist_name)

        print("  --- Beta: Laplace ---")
        params, rho_lap, psnr_lap = run_robustness(
            stego_lap, stego_lap, mag_lap, sel_lap, omega_lap, dist_name)

        # PSNR берём от базового носителя (стойкость одинакова)
        results[dist_name] = {
            "params":   params,
            "rho_base": rho_base,
            "rho_lap":  rho_lap,
            "psnr":     psnr_base,
        }

    # ── Итоговая таблица ─────────────────────────────────────
    print("\n" + "=" * 65)
    print("  ИТОГОВАЯ ТАБЛИЦА СТОЙКОСТИ (среднее ρ по параметрам)")
    print("=" * 65)
    print(f"  {'Искажение':15s}  {'Базовая (ср.ρ)':>15}  {'Laplace (ср.ρ)':>15}")
    print("-" * 55)
    for name, d in results.items():
        rb = np.mean(d["rho_base"])
        rl = np.mean(d["rho_lap"])
        print(f"  {name:15s}  {rb:>15.4f}  {rl:>15.4f}")
    print("=" * 65)

    # ── Графики ──────────────────────────────────────────────
    print("\n[Графики]")
    summary_path = save_all_plots(results, output_dir)
    individual_paths = save_individual_plots(results, output_dir)

    print(f"\n✓ Готово. Файлы в: {output_dir}/")
    return results


# ══════════════════════════════════════════════════════════════
#  Точка входа
# ══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Использование: python lab3_variant16.py <изображение> [output_dir] [alpha]")
        print("Пример:         python lab3_variant16.py lena.png lab3_output/")
        sys.exit(1)

    img_path = sys.argv[1]
    out_dir  = sys.argv[2] if len(sys.argv) > 2 else "lab3_output"
    alpha_arg = float(sys.argv[3]) if len(sys.argv) > 3 else None

    run(img_path, alpha=alpha_arg, seed=42, output_dir=out_dir)
