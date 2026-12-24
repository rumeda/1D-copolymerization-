import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares


def fit_global_pure_X_mass(filepath, x0_list, dt=10.0, N=10, fit_instrument_blank=False):
    """
    Globally fits pure-X reversible homopolymerization kinetics across multiple
    initial monomer concentrations, assuming free monomers contribute ZERO signal.

    Parameters:
    - filepath (str): Path to data file (rows=time, cols=x0)
    - x0_list (array-like): Initial monomer concentrations corresponding to columns
    - dt (float): Time interval between rows in minutes (default: 10.0)
    - N (int): Maximum chain length modeled (default: 10)
    - fit_instrument_blank (bool): If True, fits a single concentration-independent
      instrument background offset shared across all wells (default: False, so Signal(0) = 0)
    """
    df = pd.read_csv(filepath, sep=None, engine='python', header=None)
    mass_data = df.values.astype(float)
    x0_arr = np.asarray(x0_list, dtype=float)
    
    n_time, n_conc = mass_data.shape
    if n_conc != len(x0_arr):
        raise ValueError(f"Expected {len(x0_arr)} columns, but found {n_conc}.")
        
    time = np.arange(n_time) * dt

    def ode_pure_X(t, c, k_on, k_off):
        # c[0] = [X], c[1] = [XX], ..., c[N-1] = [X_N]
        dcdt = np.zeros(N)
        x = c[0]
        for L in range(1, N):
            net_rate = k_on * c[L - 1] * x - k_off * c[L]
            dcdt[L - 1] -= net_rate
            dcdt[0]     -= net_rate
            dcdt[L]     += net_rate
        return dcdt

    def simulate_column(x0, k_on, k_off):
        c0 = np.zeros(N)
        c0[0] = x0
        sol = solve_ivp(
            ode_pure_X, (time[0], time[-1]), c0,
            args=(k_on, k_off), method='LSODA', t_eval=time,
            rtol=1e-8, atol=1e-11
        )
        if not sol.success or sol.y.shape[1] != len(time):
            return None
        # Only polymerized subunits contribute to luminosity (0 at t=0 when [X] = x0)
        return x0 - sol.y[0, :]

    def residuals(params):
        k_on, k_off = np.exp(params[:2])
        blank = params[2] if fit_instrument_blank else 0.0
        res_all = []
        
        for idx, x0 in enumerate(x0_arr):
            poly_mass = simulate_column(x0, k_on, k_off)
            if poly_mass is None:
                return np.ones(mass_data.size) * 1e6
                
            pred = blank + poly_mass
            res_all.append(pred - mass_data[:, idx])
            
        return np.concatenate(res_all)

    if fit_instrument_blank:
        p0 = [np.log(1e-4), np.log(1e-2), 0.0]
        lower = [np.log(1e-9), np.log(1e-9), -np.inf]
        upper = [np.log(1e4),  np.log(1e4),   np.inf]
    else:
        p0 = [np.log(1e-4), np.log(1e-2)]
        lower = [np.log(1e-9), np.log(1e-9)]
        upper = [np.log(1e4),  np.log(1e4)]

    res = least_squares(residuals, p0, bounds=(lower, upper))
    
    k_on_fit, k_off_fit = np.exp(res.x[:2])
    kd_fit = k_off_fit / k_on_fit
    blank_fit = res.x[2] if fit_instrument_blank else 0.0
    
    fitted_curves = np.column_stack([
        blank_fit + simulate_column(x0, k_on_fit, k_off_fit)
        for x0 in x0_arr
    ])

    return {
        'k_on': k_on_fit,
        'k_off': k_off_fit,
        'K_d': kd_fit,
        'instrument_blank': blank_fit,
        'rmse': np.sqrt(np.mean(res.fun**2)),
        'time_min': time,
        'fitted_curves': fitted_curves
    }


def plot_global_fit(results, filepath, x0_list, save_path=None):
    """
    Plots raw mass concentration data alongside global ODE fit curves
    and fit residuals across all initial monomer concentrations.
    """
    raw_data = pd.read_csv(filepath, sep=None, engine='python', header=None).values.astype(float)
    time = results['time_min']
    fitted = results['fitted_curves']
    
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True,
        gridspec_kw={'height_ratios': list((3, 1)), 'hspace': 0.12}
    )
    
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(x0_list)))
    
    for idx, (x0, color) in enumerate(zip(x0_list, colors)):
        ax1.scatter(
            time, raw_data[:, idx],
            color=color, alpha=0.65, s=22, edgecolors='none',
            label=f'$x_0 = {x0}$ (Data)'
        )
        ax1.plot(
            time, fitted[:, idx],
            color=color, linewidth=2.2,
            label=f'$x_0 = {x0}$ (Fit)'
        )
        
        residuals = raw_data[:, idx] - fitted[:, idx]
        ax2.scatter(time, residuals, color=color, alpha=0.65, s=16)

    ax1.set_ylabel('Polymer Mass Concentration', fontsize=11)
    ax1.set_title(
        f"Global Homopolymerization Fit (Zero Monomer Signal)  |  "
        f"$k_{{on}} = {results['k_on']:.2e}$,  "
        f"$k_{{off}} = {results['k_off']:.2e}$,  "
        f"$K_d = {results['K_d']:.1f}$",
        fontsize=11, fontweight='bold', pad=10
    )
    ax1.grid(True, linestyle='--', alpha=0.35)
    ax1.legend(ncol=2, fontsize=8.5, frameon=True, loc='center right')

    ax2.axhline(0, color='black', linestyle='--', linewidth=1)
    ax2.set_xlabel('Time (minutes)', fontsize=11)
    ax2.set_ylabel('Residuals', fontsize=11)
    ax2.grid(True, linestyle='--', alpha=0.35)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    filepath = "mass_concentration_data.txt"
    initial_monomers = [10, 25, 50, 75, 100]

    # fit_instrument_blank=False enforces strictly 0 signal when only monomers are present
    results = fit_global_pure_X_mass(
        filepath=filepath,
        x0_list=initial_monomers,
        dt=10.0,
        N=10,
        fit_instrument_blank=False
    )

    print(f"Global k_on : {results['k_on']:.6e} [conc]^-1 min^-1")
    print(f"Global k_off: {results['k_off']:.6e} min^-1")
    print(f"Equilibrium Kd (k_off / k_on): {results['K_d']:.2f} [conc]")
    print(f"Instrument Blank: {results['instrument_blank']:.4f}")
    print(f"Fit RMSE    : {results['rmse']:.4f}")

    plot_global_fit(
        results=results,
        filepath=filepath,
        x0_list=initial_monomers,
        save_path="global_kinetics_fit_zero_monomer.png"
    )
