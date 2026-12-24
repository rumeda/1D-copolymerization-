import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.optimize import root

class FiniteReversibleCopolymer:
    """
    Models reversible, sequence-dependent 1D copolymerization of two monomers (X and Y)
    up to a maximum chain length N, including trajectory visualization.
    """
    def __init__(self, N, k_on, k_off):
        self.N = N
        self.k_on = k_on
        self.k_off = k_off
        self.K = {pair: k_on[pair] / k_off[pair] for pair in k_on}
        
        self.sequences = []
        self.seq_to_idx = {}
        self._build_state_space()
        
    def _build_state_space(self):
        def generate(current):
            if len(current) > 0:
                self.seq_to_idx[current] = len(self.sequences)
                self.sequences.append(current)
            if len(current) < self.N:
                generate(current + 'X')
                generate(current + 'Y')
        generate('')
        self.num_states = len(self.sequences)

    def _ode_rhs(self, t, c):
        dcdt = np.zeros(self.num_states)
        x = c[self.seq_to_idx['X']]
        y = c[self.seq_to_idx['Y']]
        
        for seq in self.sequences:
            if len(seq) == self.N:
                continue
                
            idx_parent = self.seq_to_idx[seq]
            c_parent = c[idx_parent]
            last_monomer = seq[-1]
            
            for m, c_m, idx_m in [('X', x, self.seq_to_idx['X']), ('Y', y, self.seq_to_idx['Y'])]:
                child_seq = seq + m
                idx_child = self.seq_to_idx[child_seq]
                c_child = c[idx_child]
                
                pair = (last_monomer, m)
                net_rate = (self.k_on[pair] * c_parent * c_m) - (self.k_off[pair] * c_child)
                
                dcdt[idx_parent] -= net_rate
                dcdt[idx_m]      -= net_rate
                dcdt[idx_child]  += net_rate
                
        return dcdt

    def simulate_dynamics(self, x0, y0, t_span, t_eval=None):
        c0 = np.zeros(self.num_states)
        c0[self.seq_to_idx['X']] = x0
        c0[self.seq_to_idx['Y']] = y0
        
        return solve_ivp(
            self._ode_rhs, t_span, c0, method='LSODA',
            t_eval=t_eval, rtol=1e-9, atol=1e-12
        )

    def solve_equilibrium_transfer_matrix(self, x0, y0):
        def mass_balance_residuals(vars_):
            x_eq, y_eq = np.exp(vars_)
            T = np.array([
                [self.K[('X', 'X')] * x_eq, self.K[('X', 'Y')] * y_eq],
                [self.K[('Y', 'X')] * x_eq, self.K[('Y', 'Y')] * y_eq]
            ])
            v_curr = np.array([x_eq, y_eq])
            total_X, total_Y = x_eq, y_eq
            
            dT_dx = np.array([[self.K[('X', 'X')], 0.0], [self.K[('Y', 'X')], 0.0]])
            dT_dy = np.array([[0.0, self.K[('X', 'Y')]], [0.0, self.K[('Y', 'Y')]]])
            
            T_pow = np.eye(2)
            dT_pow_dx = np.zeros((2, 2))
            dT_pow_dy = np.zeros((2, 2))
            ones = np.array([1.0, 1.0])
            dv_dx = np.array([1.0, 0.0])
            dv_dy = np.array([0.0, 1.0])
            
            for _ in range(2, self.N + 1):
                dT_pow_dx = dT_pow_dx @ T + T_pow @ dT_dx
                dT_pow_dy = dT_pow_dy @ T + T_pow @ dT_dy
                T_pow = T_pow @ T
                
                total_X += x_eq * (dv_dx @ T_pow @ ones + v_curr @ dT_pow_dx @ ones)
                total_Y += y_eq * (dv_dy @ T_pow @ ones + v_curr @ dT_pow_dy @ ones)
                
            return [total_X - x0, total_Y - y0]

        res = root(mass_balance_residuals, np.log([x0 * 0.5, y0 * 0.5]), method='hybr', tol=1e-12)
        x_eq, y_eq = np.exp(res.x)
        
        eq_concentrations = np.zeros(self.num_states)
        for i, seq in enumerate(self.sequences):
            conc = x_eq if seq[0] == 'X' else y_eq
            for pos in range(1, len(seq)):
                pair = (seq[pos - 1], seq[pos])
                conc *= self.K[pair] * (x_eq if seq[pos] == 'X' else y_eq)
            eq_concentrations[i] = conc
            
        return x_eq, y_eq, eq_concentrations

    def plot_trajectories(self, sol, x_eq=None, y_eq=None, top_k=6, log_y=False):
        """
        Plots three views of the concentration trajectories:
          1. Free monomers [X] and [Y] (with optional equilibrium targets)
          2. Summed concentrations grouped by chain length L = 1..N
          3. All individual sequence trajectories (highlighting the top_k most abundant)
        """
        t = sol.t
        y_data = sol.y
        
        fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), constrained_layout=True)
        
        # --- Panel 1: Free Monomers ---
        ax1 = axes[0]
        ax1.plot(t, y_data[self.seq_to_idx['X']], label='[X] (Free)', color='#1f77b4', lw=2.2)
        ax1.plot(t, y_data[self.seq_to_idx['Y']], label='[Y] (Free)', color='#ff7f0e', lw=2.2)
        
        if x_eq is not None and y_eq is not None:
            ax1.axhline(x_eq, color='#1f77b4', ls='--', alpha=0.7, label='[X] eq (Transfer Matrix)')
            ax1.axhline(y_eq, color='#ff7f0e', ls='--', alpha=0.7, label='[Y] eq (Transfer Matrix)')
            
        ax1.set_title('Free Monomer Concentrations')
        ax1.set_xlabel('Time (t)')
        ax1.set_ylabel('Concentration')
        ax1.legend(frameon=True)
        ax1.grid(True, alpha=0.3)

        # --- Panel 2: Total Concentration by Chain Length ---
        ax2 = axes[1]
        for L in range(1, self.N + 1):
            indices_L = [i for i, seq in enumerate(self.sequences) if len(seq) == L]
            total_L = np.sum(y_data[indices_L, :], axis=0)
            ax2.plot(t, total_L, label=f'Length L={L}', lw=2.0)
            
        ax2.set_title('Total Concentration by Chain Length')
        ax2.set_xlabel('Time (t)')
        ax2.set_ylabel('Summed Concentration')
        ax2.legend(frameon=True)
        ax2.grid(True, alpha=0.3)

        # --- Panel 3: All Individual Sequences ---
        ax3 = axes[2]
        # Identify top_k sequences by peak concentration across the simulation
        peak_concs = np.max(y_data, axis=1)
        top_indices = set(np.argsort(peak_concs)[::-1][:top_k])
        
        # Plot background sequences faintly first
        for i, seq in enumerate(self.sequences):
            if i not in top_indices:
                ax3.plot(t, y_data[i], color='gray', alpha=0.25, lw=1.0)
                
        # Plot top_k sequences in color with labels
        for i in np.argsort(peak_concs)[::-1][:top_k]:
            ax3.plot(t, y_data[i], label=self.sequences[i], lw=2.0)
            
        ax3.set_title(f'All {self.num_states} Sequences (Top {top_k} Highlighted)')
        ax3.set_xlabel('Time (t)')
        ax3.set_ylabel('Concentration')
        ax3.legend(title='Peak Sequences', frameon=True, ncol=2, fontsize='small')
        ax3.grid(True, alpha=0.3)

        if log_y:
            for ax in axes:
                ax.set_yscale('log')
                ax.set_ylim(bottom=1e-6)

        plt.show()


# =====================================================================
# Example Run
# =====================================================================
if __name__ == "__main__":
    N_max = 10
    k_on = {('X', 'X'): 1.0, ('X', 'Y'): 5.0, ('Y', 'X'): 5.0, ('Y', 'Y'): 1.0}
    k_off = {('X', 'X'): 2.0, ('X', 'Y'): 0.2, ('Y', 'X'): 0.2, ('Y', 'Y'): 2.0}
    
    model = FiniteReversibleCopolymer(N=N_max, k_on=k_on, k_off=k_off)
    
    # Use log-spaced time points to capture both fast initial bursts and slow relaxation
    t_eval = np.geomspace(1e-3, 50, 400)
    t_eval = np.insert(t_eval, 0, 0.0)
    
    sol = model.simulate_dynamics(x0=2.0, y0=1.5, t_span=(0, 50), t_eval=t_eval)
    x_eq, y_eq, _ = model.solve_equilibrium_transfer_matrix(x0=2.0, y0=1.5)
    
    model.plot_trajectories(sol, x_eq=x_eq, y_eq=y_eq, top_k=6, log_y=False)
