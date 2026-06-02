import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
from scipy.integrate import solve_ivp

G = 9.81

def rhs(t, y, m, L, L1, k, beta):
    """
    Правая часть системы ОДУ. y = [φ₁, ω₁, φ₂, ω₂].

    Используется каноническая форма уравнения колебаний:
        d²φ/dt² + 2β·dφ/dt + ω₀²·φ = (моменты пружины) / (m·L²)

    Здесь β — кинематический коэффициент затухания [с⁻¹], как в теории
    колебаний (а не как момент вязкого трения).
    Слагаемые с пружиной и силой тяжести — через моменты, делённые на
    момент инерции I = m·L².
    """
    phi1, w1, phi2, w2 = y
    inv_I = 1.0 / (m * L * L)
    # Затухание — канонический член 2бетта * омега
    dw1 = -2.0 * beta * w1 - (k * L1 * L1 * (phi1 - phi2) + m * G * L * phi1) * inv_I
    dw2 = -2.0 * beta * w2 - (k * L1 * L1 * (phi2 - phi1) + m * G * L * phi2) * inv_I
    return [w1, dw1, w2, dw2]

def simulate(m, L, L1, k, beta, phi1_0, phi2_0, t_max=60.0, n_points=4000):
    """
    Интегрирует систему методом Рунге-Кутты 4-5 порядка (RK45).
    """
    t_eval = np.linspace(0, t_max, n_points)
    sol = solve_ivp(
        rhs, (0, t_max), [phi1_0, 0.0, phi2_0, 0.0],
        args=(m, L, L1, k, beta),
        t_eval=t_eval, method='RK45',
        rtol=1e-8, atol=1e-10,
    )
    return sol.t, sol.y[0], sol.y[1], sol.y[2], sol.y[3]

def normal_frequencies(m, L, L1, k):
    """
    Нормальные частоты системы без затухания.
        омега_1 — синфазная (пружина не работает)
        омега_2 — противофазная (пружина растянута/сжата)
    """
    w1 = np.sqrt(G / L)
    w2 = np.sqrt(G / L + 2.0 * k * L1 * L1 / (m * L * L))
    return w1, w2

def run_tests():
    print("=" * 60)
    print("ТЕСТЫ КОРРЕКТНОСТИ ФИЗИКИ")
    print("=" * 60)
    print("\nТест 1: Синфазная мода (φ₁ = φ₂)")
    m, L, L1, k, beta = 1.0, 1.0, 0.5, 1.0, 0.0
    phi0 = 0.1
    t, p1, w1, p2, w2 = simulate(m, L, L1, k, beta, phi0, phi0, t_max=20)
    w_th = np.sqrt(G / L)
    T_th = 2 * np.pi / w_th
    zeros = np.where(np.diff(np.signbit(p1)))[0]
    if len(zeros) >= 4:
        T_num = t[zeros[2]] - t[zeros[0]]
        err = abs(T_num - T_th) / T_th
        print(f"  Период (численно):    {T_num:.4f} с")
        print(f"  Период (теория):      {T_th:.4f} с")
        print(f"  Относит. погрешность: {err:.2%}")
        assert err < 0.01, "Тест 1 провален!"
        max_diff = np.max(np.abs(p1 - p2))
        print(f"  Макс. |φ₁ - φ₂|:      {max_diff:.2e}")
        assert max_diff < 1e-6, "Маятники должны двигаться синхронно!"
    print("  ✓ ПРОЙДЕН")

    print("\nТест 2: Противофазная мода (φ₁ = -φ₂)")
    t, p1, _, p2, _ = simulate(m, L, L1, k, beta, phi0, -phi0, t_max=20)
    w_th = np.sqrt(G / L + 2 * k * L1**2 / (m * L**2))
    T_th = 2 * np.pi / w_th
    zeros = np.where(np.diff(np.signbit(p1)))[0]
    if len(zeros) >= 4:
        T_num = t[zeros[2]] - t[zeros[0]]
        err = abs(T_num - T_th) / T_th
        print(f"  Период (численно):    {T_num:.4f} с")
        print(f"  Период (теория):      {T_th:.4f} с")
        print(f"  Относит. погрешность: {err:.2%}")
        assert err < 0.01, "Тест 2 провален!"
        # Маятники должны быть в противофазе
        max_sum = np.max(np.abs(p1 + p2))
        print(f"  Макс. |φ₁ + φ₂|:      {max_sum:.2e}")
        assert max_sum < 1e-6, "Маятники должны быть в противофазе!"
    print("  ✓ ПРОЙДЕН")

    print("\nТест 3: Сохранение энергии (β = 0)")
    t, p1, w1, p2, w2 = simulate(1.0, 1.0, 0.5, 1.0, 0.0, 0.1, 0.0, t_max=30)
    I = 1.0 * 1.0**2
    E = 0.5 * I * (w1**2 + w2**2) \
      + 0.5 * 1.0 * G * 1.0 * (p1**2 + p2**2) \
      + 0.5 * 1.0 * 0.5**2 * (p1 - p2)**2
    rel_drift = (E.max() - E.min()) / E.mean()
    print(f"  Дрейф энергии: {rel_drift:.2e}")
    assert rel_drift < 1e-4, "Энергия не сохраняется!"
    print("  ✓ ПРОЙДЕН")

    print("\nТест 4: Затухающие колебания (β > 0)")
    beta_test = 0.1
    t, p1, _, p2, _ = simulate(1.0, 1.0, 0.5, 0.0, beta_test, 0.1, 0.1, t_max=30)
    decay_th = beta_test
    A_start = np.max(np.abs(p1[:200]))
    A_end = np.max(np.abs(p1[-200:]))
    decay_num = -np.log(A_end / A_start) / (t[-1] - t[100])
    err = abs(decay_num - decay_th) / decay_th
    print(f"  Скорость затухания (числ.):  {decay_num:.4f} с⁻¹")
    print(f"  Скорость затухания (теор.):  {decay_th:.4f} с⁻¹")
    print(f"  Относит. погрешность:        {err:.2%}")
    assert err < 0.05, "Тест 4 провален!"
    print("  ✓ ПРОЙДЕН")
    print("\n" + "=" * 60)
    print("ВСЕ ТЕСТЫ ПРОЙДЕНЫ. Физика корректна.")
    print("=" * 60)

def run_gui():
    m_default = 1.0 # кг
    L_default = 1.0 # м
    L1_default = 0.5 # м
    k0 = 0.5 # Н/м
    beta0 = 0.05 # с^-1
    phi1_0 = 0.2 # рад
    phi2_0 = 0.0 # рад
    T_MAX = 60.0 # с

    fig = plt.figure(figsize=(13, 7.5))
    try:
        fig.canvas.manager.set_window_title('Задача 4 — Связанные маятники')
    except Exception:
        pass

    ax_phi = fig.add_axes([0.08, 0.58, 0.88, 0.32])
    ax_w = fig.add_axes([0.08, 0.20, 0.88, 0.32])

    ax_k = fig.add_axes([0.10, 0.13, 0.55, 0.025])
    ax_beta = fig.add_axes([0.10, 0.09, 0.55, 0.025])
    ax_phi1 = fig.add_axes([0.10, 0.05, 0.55, 0.025])
    ax_phi2 = fig.add_axes([0.10, 0.01, 0.55, 0.025])

    sl_k = Slider(ax_k,    'k, Н/м',  0.0,  2.0, valinit=k0,    valstep=0.05)
    sl_beta = Slider(ax_beta, 'β, с⁻¹',  0.0,  0.2, valinit=beta0, valstep=0.005)
    sl_p1 = Slider(ax_phi1, 'φ₁(0)',  -1.0,  1.0, valinit=phi1_0, valstep=0.05)
    sl_p2 = Slider(ax_phi2, 'φ₂(0)',  -1.0,  1.0, valinit=phi2_0, valstep=0.05)

    text_info = fig.text(0.70, 0.05, '', fontsize=10, verticalalignment='bottom',
                         bbox=dict(boxstyle='round', facecolor='#f0f0f0', edgecolor='gray'))

    line_p1, = ax_phi.plot([], [], color='#e94560', lw=1.4, label='φ₁(t)')
    line_p2, = ax_phi.plot([], [], color='#0f3460', lw=1.4, label='φ₂(t)')
    ax_phi.axhline(0, color='gray', lw=0.5)
    ax_phi.set_ylabel('Угол φ, рад')
    ax_phi.set_title('Углы отклонения маятников от времени')
    ax_phi.legend(loc='upper right', fontsize=10)
    ax_phi.grid(True, alpha=0.3)

    line_w1, = ax_w.plot([], [], color='#e94560', lw=1.4, label='ω₁(t)')
    line_w2, = ax_w.plot([], [], color='#0f3460', lw=1.4, label='ω₂(t)')
    ax_w.axhline(0, color='gray', lw=0.5)
    ax_w.set_xlabel('Время t, с')
    ax_w.set_ylabel('Угл. скорость ω, рад/с')
    ax_w.set_title('Угловые скорости маятников от времени')
    ax_w.legend(loc='upper right', fontsize=10)
    ax_w.grid(True, alpha=0.3)

    def redraw(_=None):
        k    = float(sl_k.val)
        beta = float(sl_beta.val)
        p10  = float(sl_p1.val)
        p20  = float(sl_p2.val)

        t, p1, w1, p2, w2 = simulate(
            m_default, L_default, L1_default, k, beta, p10, p20,
            t_max=T_MAX, n_points=3000,
        )

        line_p1.set_data(t, p1)
        line_p2.set_data(t, p2)
        line_w1.set_data(t, w1)
        line_w2.set_data(t, w2)

        ax_phi.set_xlim(0, T_MAX)
        ax_w.set_xlim(0, T_MAX)
        # Симметричные пределы по Y
        ymax_phi = max(abs(p1).max(), abs(p2).max(), 1e-3) * 1.15
        ymax_w   = max(abs(w1).max(), abs(w2).max(), 1e-3) * 1.15
        ax_phi.set_ylim(-ymax_phi, ymax_phi)
        ax_w.set_ylim(-ymax_w, ymax_w)

        # Нормальные частоты
        wn1, wn2 = normal_frequencies(m_default, L_default, L1_default, k)
        text_info.set_text(
            f'm = {m_default} кг,  L = {L_default} м,  L₁ = {L1_default} м\n'
            f'Нормальные частоты:\n'
            f'  ω₁ = {wn1:.3f} рад/с  (синфазная)\n'
            f'  ω₂ = {wn2:.3f} рад/с  (противофазная)'
        )

        fig.canvas.draw_idle()

    def on_release(event):
        for s_ax in (ax_k, ax_beta, ax_phi1, ax_phi2):
            if event.inaxes is s_ax:
                redraw()
                return

    fig.canvas.mpl_connect('button_release_event', on_release)
    redraw()

    plt.suptitle('Связанные маятники ',
                 fontsize=12, fontweight='bold')
    plt.show()

if __name__ == '__main__':
    if len(sys.argv) > 1 and sys.argv[1] == '--test':
        run_tests()
    else:
        run_gui()