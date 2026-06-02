import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider

def gap_thickness(r, R):
    """Толщина воздушного зазора в кольцах Ньютона: h(r) = r²/(2R)."""
    return r * r / (2.0 * R)

def intensity_mono(r, wavelength, R):
    """
    Интенсивность в отражённом свете (нормирована на I0=1).

    С учётом потери π при отражении от стекла:
        I = sin²(2π·h/λ)
    """
    h = gap_thickness(r, R)
    phase = 2.0 * np.pi * h / wavelength
    return np.sin(phase) ** 2

def intensity_quasi(r, wavelength_center, delta_lambda, R, n_samples=80):
    """
    Интенсивность для квазимонохроматического света — свёртка
    монохроматической картины с гауссовым спектром (FWHM = delta_lambda).
    """
    if delta_lambda <= 0:
        return intensity_mono(r, wavelength_center, R)

    sigma = delta_lambda / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    # Берём 3σ диапазон
    lam_min = wavelength_center - 3.0 * sigma
    lam_max = wavelength_center + 3.0 * sigma
    lambdas = np.linspace(lam_min, lam_max, n_samples)
    # Гауссовы веса
    weights = np.exp(-0.5 * ((lambdas - wavelength_center) / sigma) ** 2)
    weights /= weights.sum()

    I_total = np.zeros_like(r, dtype=float)
    for lam, w in zip(lambdas, weights):
        I_total += w * intensity_mono(r, lam, R)
    return I_total


def wavelength_to_rgb(wavelength_nm):
    """
    Приближение видимого спектра в RGB (по Bruton, простая CIE-аппроксимация).
    Длина волны в нанометрах. Возвращает (R, G, B) в [0, 1].
    """
    w = wavelength_nm
    R = G = B = 0.0

    if 380 <= w < 440:
        R = -(w - 440.0) / (440.0 - 380.0)
        B = 1.0
    elif 440 <= w < 490:
        G = (w - 440.0) / (490.0 - 440.0)
        B = 1.0
    elif 490 <= w < 510:
        G = 1.0
        B = -(w - 510.0) / (510.0 - 490.0)
    elif 510 <= w < 580:
        R = (w - 510.0) / (580.0 - 510.0)
        G = 1.0
    elif 580 <= w < 645:
        R = 1.0
        G = -(w - 645.0) / (645.0 - 580.0)
    elif 645 <= w <= 780:
        R = 1.0

    # Затухание на краях видимого диапазона
    if 380 <= w < 420:
        factor = 0.3 + 0.7 * (w - 380.0) / (420.0 - 380.0)
    elif 420 <= w < 700:
        factor = 1.0
    elif 700 <= w <= 780:
        factor = 0.3 + 0.7 * (780.0 - w) / (780.0 - 700.0)
    else:
        factor = 0.0

    return (R * factor, G * factor, B * factor)


def colored_image(r2d, wavelength_center, delta_lambda, R, n_samples=80):
    """
    Цветное изображение (H, W, 3): суммирует вклады длин волн с весами
    и соответствующими RGB-цветами.
    """
    if delta_lambda <= 0:
        # Монохром — одна длина волны
        I = intensity_mono(r2d, wavelength_center, R)
        color = wavelength_to_rgb(wavelength_center * 1e9)
        img = np.stack([I * c for c in color], axis=-1)
    else:
        sigma = delta_lambda / (2.0 * np.sqrt(2.0 * np.log(2.0)))
        lambdas = np.linspace(
            wavelength_center - 3.0 * sigma,
            wavelength_center + 3.0 * sigma,
            n_samples,
        )
        weights = np.exp(-0.5 * ((lambdas - wavelength_center) / sigma) ** 2)
        weights /= weights.sum()

        img = np.zeros(r2d.shape + (3,), dtype=float)
        for lam, w in zip(lambdas, weights):
            I = intensity_mono(r2d, lam, R)
            color = wavelength_to_rgb(lam * 1e9)
            for c in range(3):
                img[..., c] += w * I * color[c]

    # Нормировка к диапазону [0, 1]
    m = img.max()
    if m > 0:
        img = img / m
    return np.clip(img, 0.0, 1.0)

def run_tests():
    print("=" * 60)
    print("ТЕСТЫ КОРРЕКТНОСТИ ФИЗИКИ")
    print("=" * 60)

    # ── Тест 1: радиусы тёмных колец r_m = sqrt(m·λ·R) ──
    print("\nТест 1: Радиусы тёмных колец")
    R = 1.0          # м
    lam = 550e-9     # м (зелёный)
    r = np.linspace(0, 3e-3, 50000)
    I = intensity_mono(r, lam, R)

    # Найдём минимумы (нули): индексы где I < порога
    # Тёмные кольца: m = 0 в центре + первые несколько
    print(f"  R = {R} м,  λ = {lam*1e9:.0f} нм")
    print(f"  {'m':>3}  {'r_теор, мм':>12}  {'r_числ, мм':>12}  {'погрешн.':>10}")
    for m in range(1, 6):
        r_theory = np.sqrt(m * lam * R)
        # Ищем минимум вблизи r_theory
        idx = np.argmin(np.abs(r - r_theory))
        # Уточняем по локальному минимуму I в окрестности
        window = 200
        lo, hi = max(0, idx - window), min(len(r), idx + window)
        local_min = lo + np.argmin(I[lo:hi])
        r_num = r[local_min]
        err = abs(r_num - r_theory) / r_theory
        print(f"  {m:>3}  {r_theory*1e3:>12.4f}  {r_num*1e3:>12.4f}  {err:>9.2%}")
        assert err < 0.01, f"Тест 1 провален для m={m}"
    print("  ✓ ПРОЙДЕН")

    # ── Тест 2: в центре должно быть темно (I=0) ──
    print("\nТест 2: Центральное тёмное пятно")
    I_center = intensity_mono(np.array([0.0]), lam, R)[0]
    print(f"  I(r=0) = {I_center:.2e}  (ожидание: 0)")
    assert I_center < 1e-10
    print("  ✓ ПРОЙДЕН")

    # ── Тест 3: квазимонохроматический свет → размытие колец на больших r ──
    print("\nТест 3: Размытие колец при увеличении Δλ")
    r_test = np.linspace(0, 5e-3, 5000)
    I_mono = intensity_mono(r_test, 550e-9, R)
    I_quasi = intensity_quasi(r_test, 550e-9, 50e-9, R)

    # Контраст (видность): (I_max - I_min) / (I_max + I_min)
    # На периферии у моно контраст ≈ 1, у квази — заметно ниже
    def contrast(I, r, r_window=(3e-3, 5e-3)):
        mask = (r >= r_window[0]) & (r <= r_window[1])
        I_w = I[mask]
        return (I_w.max() - I_w.min()) / (I_w.max() + I_w.min() + 1e-30)

    c_mono = contrast(I_mono, r_test)
    c_quasi = contrast(I_quasi, r_test)
    print(f"  Контраст на периферии (моно):  {c_mono:.3f}")
    print(f"  Контраст на периферии (квази, Δλ=50нм): {c_quasi:.3f}")
    assert c_mono > 0.9, "Моно должен иметь высокий контраст"
    assert c_quasi < 0.5, "Квази должен размывать дальние кольца"
    print("  ✓ ПРОЙДЕН")

    # ── Тест 4: число колец на радиусе r_max ≈ r²/(λR) ──
    print("\nТест 4: Число колец на заданном радиусе")
    r_max = 2e-3  # 2 мм
    N_theory = r_max**2 / (lam * R)
    # Считаем переходы через нули I (каждое полное кольцо = 2 пересечения)
    r = np.linspace(0, r_max, 100000)
    I = intensity_mono(r, lam, R)
    # Нули I (тёмные кольца): I < 1e-3
    # Считаем количество локальных минимумов
    dI = np.diff(I)
    sign_changes = np.where(np.diff(np.sign(dI)) > 0)[0]  # минимумы
    N_num = len(sign_changes)
    err = abs(N_num - N_theory) / N_theory
    print(f"  r_max = {r_max*1e3} мм,  N теор = {N_theory:.2f},  N числ = {N_num}")
    print(f"  Относит. погрешность: {err:.2%}")
    assert err < 0.05
    print("  ✓ ПРОЙДЕН")

    print("\n" + "=" * 60)
    print("ВСЕ ТЕСТЫ ПРОЙДЕНЫ. Физика корректна.")
    print("=" * 60)

def run_gui():
    R0 = 1.0 # м, радиус линзы
    lam0 = 550e-9 # м, центральная длина волны (зелёный)
    dlam0 = 0.0 # м, ширина спектра (0 = монохром)
    rmax0 = 2.0e-3 # м, область отображения (радиус)

    fig = plt.figure(figsize=(13, 7))
    try:
        fig.canvas.manager.set_window_title('Задача 2 — Кольца Ньютона')
    except Exception:
        pass

    ax_img  = fig.add_axes([0.04, 0.30, 0.42, 0.62])
    ax_plot = fig.add_axes([0.55, 0.30, 0.42, 0.62])

    ax_R    = fig.add_axes([0.10, 0.18, 0.80, 0.025])
    ax_lam  = fig.add_axes([0.10, 0.13, 0.80, 0.025])
    ax_dlam = fig.add_axes([0.10, 0.08, 0.80, 0.025])
    ax_rmax = fig.add_axes([0.10, 0.03, 0.80, 0.025])

    sl_R    = Slider(ax_R,    'R, м',         0.1,  5.0,  valinit=R0,        valstep=0.05)
    sl_lam  = Slider(ax_lam,  'λ₀, нм',       380,  780,  valinit=lam0*1e9,  valstep=5)
    sl_dlam = Slider(ax_dlam, 'Δλ, нм',       0,    200,  valinit=dlam0*1e9, valstep=2)
    sl_rmax = Slider(ax_rmax, 'размер, мм',   0.5,  5.0,  valinit=rmax0*1e3, valstep=0.5)

    dummy = np.zeros((400, 400, 3))
    im_artist = ax_img.imshow(dummy, extent=[-1, 1, -1, 1], origin='lower')
    line_artist, = ax_plot.plot([], [], lw=1.5, color='black')
    ax_plot.axhline(0, color='gray', lw=0.4)
    ax_plot.grid(True, alpha=0.3)
    ax_plot.set_xlabel('r, мм')
    ax_plot.set_ylabel('Интенсивность (отн. ед.)')
    ax_plot.set_title('Радиальное распределение интенсивности')

    def redraw(_=None):
        R = float(sl_R.val)
        lam = float(sl_lam.val) * 1e-9
        dlam = float(sl_dlam.val) * 1e-9
        rmax = float(sl_rmax.val) * 1e-3

        dr_min = lam * R / (2.0 * rmax)
        grid = int(np.clip(6.0 * 2 * rmax / dr_min, 400, 1400))
        x = np.linspace(-rmax, rmax, grid)
        y = np.linspace(-rmax, rmax, grid)
        XX, YY = np.meshgrid(x, y)
        r2d = np.sqrt(XX * XX + YY * YY)
        img = colored_image(r2d, lam, dlam, R)

        im_artist.set_data(img)
        im_artist.set_extent([-rmax * 1e3, rmax * 1e3, -rmax * 1e3, rmax * 1e3])
        ax_img.set_xlabel('x, мм')
        ax_img.set_ylabel('y, мм')

        mode = 'монохром' if dlam == 0 else f'квази, Δλ={dlam*1e9:.0f}нм'
        ax_img.set_title(
            f'Кольца Ньютона   R={R:.2f} м,  λ₀={lam*1e9:.0f} нм  ({mode})',
            fontsize=10
        )

        r_line = np.linspace(0, rmax, 2000)
        if dlam == 0:
            I_line = intensity_mono(r_line, lam, R)
        else:
            I_line = intensity_quasi(r_line, lam, dlam, R)
        if I_line.max() > 0:
            I_line = I_line / I_line.max()

        line_artist.set_data(r_line * 1e3, I_line)
        ax_plot.set_xlim(0, rmax * 1e3)
        ax_plot.set_ylim(-0.05, 1.1)

        m = 1
        while True:
            r_m = np.sqrt(m * lam * R)
            if r_m > rmax:
                break
            m += 1
        n_rings = m - 1

        ax_plot.set_title(
            f'I(r)   видно ≈{n_rings} тёмных колец на {rmax * 1e3:.1f} мм',
            fontsize=10
        )
        fig.canvas.draw_idle()

    def on_release(event):
        for s_ax in (ax_R, ax_lam, ax_dlam, ax_rmax):
            if event.inaxes is s_ax:
                redraw()
                return

    fig.canvas.mpl_connect('button_release_event', on_release)
    redraw()

    plt.suptitle('Кольца Ньютона ', fontsize=12, fontweight='bold')
    plt.show()

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--test':
        run_tests()
    else:
        run_gui()