import numpy as np
import matplotlib.pyplot as plt
from math import sqrt
import scipy.optimize
import time
import warnings
import optuna

warnings.filterwarnings('ignore')
plt.rcParams['font.size'] = 10
plt.style.use('default')

GLOBAL_F_CNT = 0
GLOBAL_GRAD_F_CNT = 0
GLOBAL_HESS_F_CNT = 0

def reset_counters():
    global GLOBAL_F_CNT, GLOBAL_GRAD_F_CNT, GLOBAL_HESS_F_CNT
    GLOBAL_F_CNT = 0
    GLOBAL_GRAD_F_CNT = 0
    GLOBAL_HESS_F_CNT = 0

def grad(f, x, h=1e-5):
    global GLOBAL_F_CNT, GLOBAL_GRAD_F_CNT
    x = np.asarray(x, dtype=float)
    n = x.size
    g = np.zeros(n, dtype=float)

    for i in range(n):
        e = np.zeros(n)
        e[i] = h
        f_plus = f(x + e)
        f_minus = f(x - e)
        GLOBAL_F_CNT += 2
        g[i] = (f_plus - f_minus) / (2 * h)

    GLOBAL_GRAD_F_CNT += 1
    return g

def hessian(f, x, h=1e-5):
    global GLOBAL_F_CNT, GLOBAL_HESS_F_CNT
    x = np.asarray(x, dtype=float)
    n = x.size
    H = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(n):
            e_i = np.zeros(n)
            e_j = np.zeros(n)
            e_i[i] = h
            e_j[j] = h

            if i == j:
                H[i, j] = (f(x + e_i) - 2*f(x) + f(x - e_i)) / (h**2)
                GLOBAL_F_CNT += 3
            else:
                H[i, j] = (f(x + e_i + e_j) - f(x + e_i - e_j) -
                          f(x - e_i + e_j) + f(x - e_i - e_j)) / (4 * h**2)
                GLOBAL_F_CNT += 4

    GLOBAL_HESS_F_CNT += 1
    return H

def golden_ratio_search(f, a, b, eps=1e-6):
    """Собственный метод золотого сечения"""
    global GLOBAL_F_CNT
    gr = (sqrt(5) - 1) / 2
    x1 = a + (1 - gr) * (b - a)
    x2 = a + gr * (b - a)
    f1 = f(x1)
    f2 = f(x2)
    GLOBAL_F_CNT += 2

    while (b - a) > eps:
        if f1 > f2:
            a = x1
            x1 = x2
            f1 = f2
            x2 = a + gr * (b - a)
            f2 = f(x2)
            GLOBAL_F_CNT += 1
        else:
            b = x2
            x2 = x1
            f2 = f1
            x1 = a + (1 - gr) * (b - a)
            f1 = f(x1)
            GLOBAL_F_CNT += 1
    return (a + b) / 2


def newton_method_custom(f, x0, max_iter=1000, tol=1e-6, line_search=True):
    """Собственная реализация метода Ньютона"""
    x = np.array(x0, dtype=float)
    history = [x.copy()]

    for iteration in range(max_iter):
        g = grad(f, x)
        H = hessian(f, x)

        if np.linalg.norm(g) < tol:
            break

        try:
            reg = 1e-8
            attempts = 0
            while attempts < 10:
                try:
                    H_reg = H + reg * np.eye(len(H))
                    d = np.linalg.solve(H_reg, -g)
                    break
                except np.linalg.LinAlgError:
                    reg *= 10
                    attempts += 1
            else:
                d = -g / np.linalg.norm(g)

        except Exception:
            d = -g / np.linalg.norm(g)

        if line_search:
            def phi(alpha):
                return f(x + alpha * d)

            if np.dot(g, d) > 0:
                d = -d

            try:
                alpha = golden_ratio_search(phi, 0, 1.0)
            except:
                alpha = 0.1
        else:
            alpha = 1.0

        x = x + alpha * d
        history.append(x.copy())
    return np.array(history)

def scipy_newton_cg(f, x0):
    """Newton-CG из scipy"""
    reset_counters()
    history = []

    def callback(xk):
        history.append(xk.copy())

    def objective(x):
        global GLOBAL_F_CNT
        GLOBAL_F_CNT += 1
        return f(x)

    def gradient(x):
        return grad(f, x)

    def hess(x):
        return hessian(f, x)

    try:
        result = scipy.optimize.minimize(
            objective, x0, method='Newton-CG',
            jac=gradient, hess=hess, callback=callback,
            options={'xtol': 1e-6, 'maxiter': 1000}
        )
        if len(history) == 0:
            history = [np.array(x0), result.x]
    except:
        history = [np.array(x0)]

    return np.array(history)

def scipy_bfgs(f, x0):
    """BFGS из scipy"""
    reset_counters()
    history = []

    def callback(xk):
        history.append(xk.copy())

    def objective(x):
        global GLOBAL_F_CNT
        GLOBAL_F_CNT += 1
        return f(x)

    def gradient(x):
        return grad(f, x)

    try:
        result = scipy.optimize.minimize(
            objective, x0, method='BFGS',
            jac=gradient, callback=callback,
            options={'gtol': 1e-6, 'maxiter': 1000}
        )
        if len(history) == 0:
            history = [np.array(x0), result.x]
    except:
        history = [np.array(x0)]

    return np.array(history)

def scipy_lbfgs(f, x0):
    """L-BFGS-B из scipy"""
    reset_counters()
    history = []

    def callback(xk):
        history.append(xk.copy())

    def objective(x):
        global GLOBAL_F_CNT
        GLOBAL_F_CNT += 1
        return f(x)

    def gradient(x):
        return grad(f, x)

    try:
        result = scipy.optimize.minimize(
            objective, x0, method='L-BFGS-B',
            jac=gradient, callback=callback,
            options={'gtol': 1e-6, 'maxiter': 1000}
        )
        if len(history) == 0:
            history = [np.array(x0), result.x]
    except:
        history = [np.array(x0)]

    return np.array(history)

def scipy_nelder_mead(f, x0):
    """Nelder-Mead из scipy"""
    reset_counters()
    history = []

    def callback(xk):
        history.append(xk.copy())

    def objective(x):
        global GLOBAL_F_CNT
        GLOBAL_F_CNT += 1
        return f(x)

    try:
        result = scipy.optimize.minimize(
            objective, x0, method='Nelder-Mead',
            callback=callback,
            options={'xatol': 1e-6, 'maxiter': 1000}
        )
        if len(history) == 0:
            history = [np.array(x0), result.x]
    except:
        history = [np.array(x0)]

    return np.array(history)


def quadratic_well_conditioned(x):
    return (x[0] - 1)**2 + (x[1] - 1)**2

def quadratic_bad_conditioned(x):
    return 0.1 * x[0]**2 + 3 * x[1]**2

def quadratic_mixed(x):
    return x[0]**2 - 2*x[0]*x[1] + 5*x[1]**2

def rosenbrock_function(x):
    return 100 * (x[1] - x[0]**2)**2 + (1 - x[0])**2

def himmelblau_function(x):
    return (x[0]**2 + x[1] - 11)**2 + (x[0] + x[1]**2 - 7)**2

def beale_function(x):
    return ((1.5 - x[0] + x[0]*x[1])**2 +
            (2.25 - x[0] + x[0]*x[1]**2)**2 +
            (2.625 - x[0] + x[0]*x[1]**3)**2)

def trigonometric(x):
    return np.sin(x[0]) * np.cos(x[1]) + 0.1 * (x[0]**2 + x[1]**2) + 1


def optuna_grad_descent(trial, f, start_point):
    initial_lr = trial.suggest_float("initial_lr", 1e-3, 1.0, log=True)
    decay_rate = trial.suggest_float("decay_rate", 1e-4, 0.1, log=True)
    max_iter = trial.suggest_int("max_iter", 100, 2000)

    x = np.array(start_point, dtype=float)
    for i in range(max_iter):
        g = grad(f, x)
        step = initial_lr / (1.0 + decay_rate * i)
        x = x - step * g
        if np.linalg.norm(g) < 1e-6:
            break
    return f(x)


def optimization_target_newton(trial, f, start_point):
    tol = trial.suggest_float("tol", 1e-8, 1e-2, log=True)
    use_line_search = trial.suggest_categorical("line_search", [True, False])
    max_iter = trial.suggest_int("max_iter", 100, 2000)

    trajectory = newton_method_custom(f, start_point,
                                      max_iter=max_iter,
                                      tol=tol,
                                      line_search=use_line_search)
    final_point = trajectory[-1]
    return f(final_point)


def test_default_parameters(f, start_point):
    default_gd_params = {
        'initial_lr': 0.01,
        'decay_rate': 0.01,
        'max_iter': 1000
    }

    default_newton_params = {
        'tol': 1e-6,
        'line_search': True,
        'max_iter': 1000
    }

    x = np.array(start_point, dtype=float)
    for i in range(default_gd_params['max_iter']):
        g = grad(f, x)
        step = default_gd_params['initial_lr'] / (1.0 + default_gd_params['decay_rate'] * i)
        x = x - step * g
        if np.linalg.norm(g) < 1e-6:
            break
    gd_result = f(x)

    trajectory = newton_method_custom(f, start_point, **default_newton_params)
    newton_result = f(trajectory[-1])

    return {
        'gd_default': gd_result,
        'newton_default': newton_result,
        'gd_params': default_gd_params,
        'newton_params': default_newton_params
    }


def hyperparameter_optimization():
    print("\nОптимизация гиперпараметров")
    print("=" * 60)
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    functions = [
        (rosenbrock_function, "Функция Розенброка", np.array([-1.2, 1.0])),
        (himmelblau_function, "Функция Химмельблау", np.array([3.0, 2.0]))
    ]

    results_summary = []

    for f, name, start in functions:
        print(f"\nФункция: {name}")
        print("=" * 60)

        print("Тестирование дефолтных параметров")
        default_results = test_default_parameters(f, start)

        study_gd = optuna.create_study(direction="minimize")
        study_gd.optimize(lambda trial: optuna_grad_descent(trial, f, start),
                          n_trials=30, show_progress_bar=True)

        study_newton = optuna.create_study(direction="minimize")
        study_newton.optimize(lambda trial: optimization_target_newton(trial, f, start),
                              n_trials=30, show_progress_bar=True)

        results_summary.append({
            'function': name,
            'gd_default': default_results['gd_default'],
            'newton_default': default_results['newton_default'],
            'gd_best': study_gd.best_value,
            'gd_params': study_gd.best_params,
            'newton_best': study_newton.best_value,
            'newton_params': study_newton.best_params
        })

        print(f"\nТаблица результатов ({name}):")
        print(f"{'Метод':<15} {'Default f(x)':<15} {'Optimized f(x)':<20}")
        print("-" * 60)
        print(f"{'Grad. Descent':<15} {default_results['gd_default']:<15.2e} {study_gd.best_value:<20.2e}")
        print(f"{'Newton':<15} {default_results['newton_default']:<15.2e} {study_newton.best_value:<20.2e}")

    print("\nСравнение по функциям")
    print("=" * 60)
    print(f"{'Функция':<25} {'Метод':<15} {'Default f(x)':<15} {'Optimized f(x)':<20}")
    print("=" * 60)

    for result in results_summary:
        print(f"{result['function']:<25} {'Grad. Descent':<15} {result['gd_default']:<15.2e} {result['gd_best']:<20.2e}")
        print(f"{'':<25} {'Newton':<15} {result['newton_default']:<15.2e} {result['newton_best']:<20.2e}")

    print("\nНайденные оптимальные параметры:")
    for result in results_summary:
        print(f"\n{name}:")
        print(f"   Градиентный спуск:")
        print(f"     learning_rate: {result['gd_params']['initial_lr']:.6f} (default: 0.01)")
        print(f"     decay_rate: {result['gd_params']['decay_rate']:.6f} (default: 0.01)")
        print(f"     max_iter: {result['gd_params']['max_iter']} (default: 1000)")
        print(f"   Метод Ньютона:")
        print(f"     tolerance: {result['newton_params']['tol']:.2e} (default: 1e-6)")
        print(f"     line_search: {result['newton_params']['line_search']} (default: True)")
        print(f"     max_iter: {result['newton_params']['max_iter']} (default: 1000)")



def investigate_advanced_methods():
    print("Исследование эффективности метода Ньютона и квазиньютоновских методов")

    methods = {
        'Newton (собственный)': lambda f, x0: newton_method_custom(f, x0, line_search=True),
        'Newton-CG (scipy)': scipy_newton_cg,
        'BFGS (scipy)': scipy_bfgs,
        'L-BFGS-B (scipy)': scipy_lbfgs,
        'Nelder-Mead (scipy)': scipy_nelder_mead,
    }

    test_functions = [
        (quadratic_well_conditioned, "Хорошо обусловленная квадратичная", (-2, 4), (-2, 4)),
        (quadratic_bad_conditioned, "Плохо обусловленная квадратичная", (-3, 3), (-1, 1)),
        (quadratic_mixed, "x² - 2xy + 5y²", (-3, 3), (-3, 3)),
        (rosenbrock_function, "Функция Розенброка", (-2, 2), (-1, 3)),
        (himmelblau_function, "Мультимодальная функция", (-5, 5), (-5, 5)),
        (beale_function, "Функция Била", (-4, 4), (-4, 4)),
        (trigonometric, "Тригонометрическая", (-3, 3), (-3, 3)),
    ]

    start_points = [
        np.array([2.0, 2.0])
    ]

    for func, func_name, x_range, y_range in test_functions:
        print(f"\n{'='*60}")
        print(f"Исследование: {func_name}")
        print(f"{'='*60}")

        for start_idx, start_point in enumerate(start_points):
            print(f"\nСтартовая точка {start_idx + 1}: {start_point}")
            print("-" * 40)

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))

            x_vals = np.linspace(x_range[0], x_range[1], 100)
            y_vals = np.linspace(y_range[0], y_range[1], 100)
            X, Y = np.meshgrid(x_vals, y_vals)
            Z = np.zeros_like(X)

            for i in range(X.shape[0]):
                for j in range(X.shape[1]):
                    try:
                        Z[i, j] = func([X[i, j], Y[i, j]])
                    except:
                        Z[i, j] = np.inf

            valid_z = Z[np.isfinite(Z)]
            if len(valid_z) > 0:
                z_min, z_max = np.percentile(valid_z, [1, 99])
                Z = np.clip(Z, z_min, z_max)

            try:
                levels = 25
                contour = ax1.contour(X, Y, Z, levels=levels, alpha=0.7)
                ax1.clabel(contour, inline=True, fontsize=8)
            except:
                pass

            ax1.set_xlabel('X', fontsize=12)
            ax1.set_ylabel('Y', fontsize=12)
            ax1.set_title(f'{func_name}', fontsize=12)
            ax1.grid(True, alpha=0.3)

            ax2 = fig.add_subplot(122, projection='3d')
            try:
                ax2.set_xlabel('X')
                ax2.set_ylabel('Y')
                ax2.set_zlabel('f(x,y)')
                ax2.set_title(f'{func_name}\n')
            except:
                ax2.text(0.5, 0.5, 0.5, 'Ошибка построения 3D',
                        transform=ax2.transAxes, ha='center', va='center')

            results = []
            colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink']

            for method_idx, (method_name, method_func) in enumerate(methods.items()):
                try:
                    reset_counters()
                    start_time = time.time()

                    if method_name == 'Newton (собственный)':
                        trajectory = newton_method_custom(func, start_point, line_search=True)
                    else:
                        trajectory = method_func(func, start_point)

                    end_time = time.time()

                    if len(trajectory) > 0:
                        final_point = trajectory[-1]
                        final_value = func(final_point)
                        iterations = len(trajectory) - 1

                        results.append({
                            'method': method_name,
                            'final_point': final_point,
                            'final_value': final_value,
                            'iterations': iterations,
                            'f_calls': GLOBAL_F_CNT,
                            'grad_calls': GLOBAL_GRAD_F_CNT,
                            'hess_calls': GLOBAL_HESS_F_CNT,
                            'time': end_time - start_time,
                            'trajectory': trajectory,
                            'converged': final_value < 1e-6
                        })

                        color = colors[method_idx % len(colors)]
                        if len(trajectory) > 1:
                            ax1.plot(trajectory[:, 0], trajectory[:, 1], 'o-',
                                   color=color, markersize=4, linewidth=2,
                                   alpha=0.8, label=f'{method_name} ({iterations} итер.)')

                        try:
                            z_traj = [func(point) for point in trajectory]
                            ax2.plot(trajectory[:, 0], trajectory[:, 1], z_traj,
                                   'o-', color=color, markersize=4, linewidth=2)
                        except:
                            pass

                        status = "Сходится" if final_value < 1e-6 else "Не сходится"
                        print(f"\n{method_name}: {status}")
                        print(f"  Конечная точка: [{final_point[0]:.6f}, {final_point[1]:.6f}]")
                        print(f"  Значение функции: {final_value:.2e}")
                        print(f"  Итерации: {iterations}")
                        print(f"  Вызовы функции: {GLOBAL_F_CNT}")
                        print(f"  Вызовы градиента: {GLOBAL_GRAD_F_CNT}")
                        print(f"  Вызовы гессиана: {GLOBAL_HESS_F_CNT}")
                        print(f"  Время: {end_time - start_time:.4f} сек")

                except Exception as e:
                    print(f"\nОшибка в методе {method_name}: {str(e)}")
                    continue

            ax1.plot(start_point[0], start_point[1], 'go', color='green',
                    markersize=8, label='Старт', zorder=10)
            try:
                ax2.scatter(start_point[0], start_point[1], func(start_point),
                          color='black', s=100, marker='s')
            except:
                pass

            ax1.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
            plt.tight_layout()
            plt.show()

            if results:
                print(f"\nРезультаты")
                print("-" * 120)
                header = f"{'Метод':<25} {'Конечная точка':<30} {'f(x)':<12} {'Итер.':<6} {'f calls':<8} {'grad':<6} {'H':<4} {'Время':<8} {'Статус':<10}"
                print(header)
                print("-" * 120)

                for result in results:
                    point_str = f"[{result['final_point'][0]:.4f}, {result['final_point'][1]:.4f}]"
                    status = "OK" if result['converged'] else "FAIL"

                    print(f"{result['method']:<25} {point_str:<30} "
                          f"{result['final_value']:<12.2e} {result['iterations']:<6} "
                          f"{result['f_calls']:<8} {result['grad_calls']:<6} "
                          f"{result['hess_calls']:<4} {result['time']:<8.4f} {status:<10}")



def main():
    investigate_advanced_methods()
    print(f"\n\n{'='*60}")
    hyperparameter_optimization()

if __name__ == "__main__":
    main()