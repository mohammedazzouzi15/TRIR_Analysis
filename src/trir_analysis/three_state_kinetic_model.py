"""
Three-State Kinetic Model for Transient IR Spectroscopy
========================================================

This module implements a three-state kinetic model to fit transient IR data:
- Ground State (GS): Initial bleached state population
- Exciton (EX): Excited state formed upon photoexcitation
- Polaron (P): Charge-separated state formed from exciton

Kinetic Model:
    Upon excitation, population is instantaneously transferred to EX state.

    EX --k_1--> GS
       |       ^
       k2      |
       |       k_2
       v       |
       P --k3--+

Rate equations:
    d[GS]/dt = k_1*[EX] + k_2*[P]
    d[EX]/dt = -(k_1 + k2)*[EX] + k3*[P]
    d[P]/dt = k2*[EX] - k3*[P] - k_2*[P]

Where:
    k_1: EX -> GS recombination
    k2:  EX -> P charge separation
    k3:  P -> EX back reaction
    k_2: P -> GS direct recombination

Each state contributes to the signal at each wavelength:
    Signal(λ,t) = A_GS(λ)*[GS](t) + A_EX(λ)*[EX](t) + A_P(λ)*[P](t)
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
from scipy.optimize import minimize, differential_evolution
from scipy.integrate import solve_ivp
from plot_transient_ir import read_transient_ir_data
from itertools import product


def save_panel_data_to_csv(
    data_dict, figure_name, panel_title, csv_folder="figure_data_csv"
):
    """
    Save panel data to a CSV file.

    Parameters:
    -----------
    data_dict : dict
        Dictionary with column names as keys and data arrays as values
    figure_name : str
        Name of the figure (without extension)
    panel_title : str
        Title of the panel (will be cleaned for filename)
    csv_folder : str
        Folder name to store CSV files
    """
    # Create CSV folder if it doesn't exist
    if not os.path.exists(csv_folder):
        os.makedirs(csv_folder)
        print(f"Created folder: {csv_folder}")

    # Clean panel title for filename
    clean_panel_title = (
        panel_title.replace(" ", "_")
        .replace("(", "")
        .replace(")", "")
        .replace("=", "eq")
        .replace("²", "2")
        .replace("⁻¹", "inv")
        .replace("cm", "cm")
        .replace("°", "deg")
    )

    # Create filename
    filename = f"{figure_name}_{clean_panel_title}.csv"
    filepath = os.path.join(csv_folder, filename)

    # Create DataFrame and save
    df = pd.DataFrame(data_dict)
    df.to_csv(filepath, index=False)
    print(f"Saved panel data: {filepath}")


class ThreeStateKineticModel:
    """
    Three-state kinetic model for transient IR spectroscopy.

    States: Ground State (GS) -> Exciton (EX) -> Polaron (P)
    """

    def __init__(self, wavelengths, time_delays, fit_results_directory="sampling_output", fit_results_file="fit_results.txt"):
        """
        Initialize the kinetic model.

        Parameters:
        -----------
        wavelengths : array
            Wavelengths to fit (cm-1)
        time_delays : array
            Time delays for the kinetic traces (ps)
        """
        self.wavelengths = np.array(wavelengths)
        self.time_delays = np.array(time_delays)
        self.n_wavelengths = len(wavelengths)
        self.n_times = len(time_delays)

        # Model parameters will be set during fitting
        self.fitted_params = None
        self.fitted_populations = None
        self.fitted_spectra = None
        self.populations = None

        self.fit_results_directory = fit_results_directory
        self.fit_results_file = fit_results_file
        os.makedirs(self.fit_results_directory, exist_ok=True)
        self.file_path = os.path.join(self.fit_results_directory, self.fit_results_file)

    def rate_equations(self, t, populations, k_1, k2, k3, k_2):
        """
        Rate equations for the three-state model with polaron recombination.

        Parameters:
        -----------
        t : float
            Time point
        populations : array
            [GS, EX, P] populations at time t
        k_1, k2, k3, k_2 : float
            Rate constants (ps^-1)
            k_1: EX -> GS recombination
            k2: EX -> P charge separation
            k3: P -> EX back reaction
            k_2: P -> GS direct recombination

        Returns:
        --------
        dpdt : array
            Time derivatives of populations
        """
        GS, EX, P = populations

        dGS_dt = k_1 * EX + k_2 * P
        dEX_dt = -(k_1 + k2) * EX + k3 * P
        dP_dt = k2 * EX - k3 * P - k_2 * P

        return [dGS_dt, dEX_dt, dP_dt]

    def solve_populations(self, k_1, k2, k3, k_2, initial_conditions=None):
        """
        Solve the rate equations to get population dynamics.

        Parameters:
        -----------
        k_1, k2, k3, k_2 : float
            Rate constants (ps^-1)
            k_1: EX -> GS recombination
            k2: EX -> P charge separation
            k3: P -> EX back reaction
            k_2: P -> GS direct recombination
        initial_conditions : array, optional
            Initial populations [GS0, EX0, P0]. Default: [-1, 1, 0]

        Returns:
        --------
        populations : array
            Population dynamics [n_times x 3] for [GS, EX, P]
        """
        if initial_conditions is None:
            initial_conditions = [
                -1.0,
                1.0,
                0.0,
            ]  # Start with bleach in GS, excited population in EX

        # Solve the differential equations
        sol = solve_ivp(
            self.rate_equations,
            [self.time_delays[0], self.time_delays[-1]],
            initial_conditions,
            args=(k_1, k2, k3, k_2),
            t_eval=self.time_delays,
            method="RK45",
            rtol=1e-8,
        )

        if not sol.success:
            raise RuntimeError("Failed to solve rate equations")

        # Return populations as [n_times x 3]
        return sol.y.T

    def calculate_signal(self, populations, amplitudes):
        """
        Calculate the signal from population dynamics and spectral amplitudes.

        Parameters:
        -----------
        populations : array
            Population dynamics [n_times x 3] for [GS, EX, P]
        amplitudes : array
            Spectral amplitudes [n_wavelengths x 3] for [A_GS, A_EX, A_P]

        Returns:
        --------
        signal : array
            Calculated signal [n_times x n_wavelengths]
        """
        # Signal(t,λ) = Σ A_i(λ) * N_i(t)
        signal = np.dot(populations, amplitudes.T)

        return signal

    def objective_function_sequential(
        self,
        params,
        experimental_data,
        weights=None,
        fixed_parameters={},
        params_to_fit={},
        amplitude_bounds=[],
    ):
        """
        Objective function for fitting.

        Parameters:
        -----------
        params : array
            Flattened parameter array containing:
            [k_1, k2, k3, k_2, A_GS(λ1), A_EX(λ1), A_P(λ1), ..., A_GS(λn), A_EX(λn), A_P(λn)]
        experimental_data : array
            Experimental kinetic traces [n_times x n_wavelengths]
        weights : array, optional
            Weights for each data point

        Returns:
        --------
        chi_squared : float
            Chi-squared value
        """
        try:
            # Extract rate constants
            # ...existing code...
            params_dict = {}
            for key, value in fixed_parameters.items():
                params_dict[key] = value
            counter = 0
            for key in params_to_fit:
                params_dict[key] = params[counter]
                counter += 1
                if counter > len(params):
                    break
            if any(k not in params_dict for k in ["k_1", "k2", "k3", "k_2"]):
                raise ValueError("Missing rate constants")
            # Now use params_dict['k_1'], params_dict['k2'], etc.
            k_1 = params_dict["k_1"]
            k2 = params_dict["k2"]
            k3 = params_dict["k3"]
            k_2 = params_dict["k_2"]

            # Solve population dynamics
            # populations = self.solve_populations(k_1, k2, k3, k_2)
            fixed_rate_constants = {"k_1": k_1, "k2": k2, "k3": k3, "k_2": k_2}
            result = differential_evolution(
                self._amplitude_only_objective,
                amplitude_bounds,
                args=(experimental_data, weights, fixed_rate_constants),
                maxiter=20,
                popsize=15,
                seed=42,
                disp=False,
            )
            amplitudes = result.x.reshape(self.n_wavelengths, 3)
            # Calculate predicted signal
            predicted_signal = self.calculate_signal(self.populations, amplitudes)

            # Calculate residuals
            residuals = experimental_data - predicted_signal

            # Apply weights if provided
            if weights is not None:
                residuals *= weights

            # Return chi-squared
            chi_squared = np.sum(residuals**2)
            print("k1", k_1, "k2", k2, "k3", k3, "k_2", k_2, "chi_squared", chi_squared)
           
            
            if not os.path.exists(self.file_path):
                with open(self.file_path, "a") as f:
                    f.write("k1, k2, k3, k_2, chi_squared\n")

            with open(self.file_path, "a") as f:
                f.write(f"{k_1}, {k2}, {k3}, {k_2}, {chi_squared}\n")
            self.populations = None
            return chi_squared

        except Exception as e:
            print(f"Error in objective function: {e}")
            # Return large value if calculation fails
            return 1e10

    def objective_function(
        self,
        params,
        experimental_data,
        weights=None,
        fixed_parameters={},
        params_to_fit={},
    ):
        """
        Objective function for fitting.

        Parameters:
        -----------
        params : array
            Flattened parameter array containing:
            [k_1, k2, k3, k_2, A_GS(λ1), A_EX(λ1), A_P(λ1), ..., A_GS(λn), A_EX(λn), A_P(λn)]
        experimental_data : array
            Experimental kinetic traces [n_times x n_wavelengths]
        weights : array, optional
            Weights for each data point

        Returns:
        --------
        chi_squared : float
            Chi-squared value
        """
        try:
            # Extract rate constants
            # ...existing code...
            params_dict = {}
            for key, value in fixed_parameters.items():
                params_dict[key] = value
            counter = 0
            for key in params_to_fit:
                params_dict[key] = params[counter]
                counter += 1
            if any(k not in params_dict for k in ["k_1", "k2", "k3", "k_2"]):
                raise ValueError("Missing rate constants")
            # Now use params_dict['k_1'], params_dict['k2'], etc.
            k_1 = params_dict["k_1"]
            k2 = params_dict["k2"]
            k3 = params_dict["k3"]
            k_2 = params_dict["k_2"]
            amplitude_params = []
            for wavelength in self.wavelengths:
                amp = (
                    params_dict[f"A_GS({wavelength})"],
                    params_dict[f"A_EX({wavelength})"],
                    params_dict[f"A_P({wavelength})"],
                )
                amplitude_params.append(amp)

            # Extract spectral amplitudes
            amplitudes = np.array(amplitude_params)
            # check that amplitudes have the correct shape

            if amplitudes.shape != (self.n_wavelengths, 3):
                raise ValueError("Amplitudes have incorrect shape")

            # Solve population dynamics
            populations = self.solve_populations(k_1, k2, k3, k_2)

            # Calculate predicted signal
            predicted_signal = self.calculate_signal(populations, amplitudes)

            # Calculate residuals
            residuals = experimental_data - predicted_signal

            # Apply weights if provided
            if weights is not None:
                residuals *= weights

            # Return chi-squared
            chi_squared = np.sum(residuals**2)

            return chi_squared

        except Exception as e:
            print(f"Error in objective function: {e}")
            # Return large value if calculation fails
            return 1e10

    def _amplitude_only_objective(
        self, amplitude_params, experimental_data, weights, fixed_rate_constants
    ):
        """
        Objective function for fitting amplitudes only with fixed kinetics.

        Parameters:
        -----------
        amplitude_params : array
            Flattened amplitude array containing:
            [A_GS(λ1), A_EX(λ1), A_P(λ1), ..., A_GS(λn), A_EX(λn), A_P(λn)]
        experimental_data : array
            Experimental kinetic traces [n_times x n_wavelengths]
        weights : array, optional
            Weights for each data point
        fixed_rate_constants : dict
            Fixed rate constants {'k_1': value, 'k2': value, 'k3': value, 'k_2': value}

        Returns:
        --------
        chi_squared : float
            Chi-squared value
        """
        try:
            # Use fixed rate constants
            k_1 = fixed_rate_constants["k_1"]
            k2 = fixed_rate_constants["k2"]
            k3 = fixed_rate_constants["k3"]
            k_2 = fixed_rate_constants["k_2"]

            # Extract spectral amplitudes
            amplitudes = amplitude_params.reshape(self.n_wavelengths, 3)

            # Solve population dynamics with fixed kinetics
            if self.populations is None:
                self.populations = self.solve_populations(k_1, k2, k3, k_2)

            # Calculate predicted signal

            predicted_signal = self.calculate_signal(self.populations, amplitudes)

            # Calculate residuals
            residuals = experimental_data - predicted_signal

            # Apply weights if provided
            if weights is not None:
                residuals *= weights

            # Return chi-squared
            chi_squared = np.sum(residuals**2)

            return chi_squared

        except Exception:
            # Return large value if calculation fails
            return 1e10

    def fit_model(
        self,
        experimental_data,
        method="differential_evolution",
        rate_bounds={},  # {"k_1":(1e-6, 1.0)},
        amplitude_bounds={
            "A_GS(1200)": (-1.0, 1.0),
            "A_EX(1200)": (-1.0, 1.0),
            "A_P(1200)": (-1.0, 1.0),
        },
        weights=None,
        maxiter=1000,
        fit_kinetics=True,
        fixed_rate_constants=None,
        sampling_method="random",
        n_samples_per_param=2,
    ):
        """
        Fit the three-state model to experimental data.

        Parameters:
        -----------
        experimental_data : array
            Experimental kinetic traces [n_times x n_wavelengths]
        method : str
            Optimization method ('differential_evolution' or 'minimize')
        rate_bounds : dict
            (min, max) bounds for rate constants (ps^-1)
        amplitude_bounds : dict
            (min, max) bounds for spectral amplitudes
        weights : array, optional
            Weights for each data point
        maxiter : int
            Maximum number of iterations
        fit_kinetics : bool
            If True, fit both kinetics and amplitudes. If False, only fit amplitudes.
        fixed_rate_constants : dict, optional
            Fixed rate constants when fit_kinetics=False. Format: {'k_1': value, 'k2': value, 'k3': value, 'k_2': value}

        Returns:
        --------
        result : dict
            Fitting results with optimized parameters
        """
        if not fit_kinetics and fixed_rate_constants is None:
            raise ValueError(
                "When fit_kinetics=False, must provide fixed_rate_constants"
            )

        if not fit_kinetics:
            print("Fitting amplitude parameters only (kinetics fixed)...")
            print(
                f"Fixed rate constants: k_1={fixed_rate_constants['k_1']:.4f}, "
                f"k2={fixed_rate_constants['k2']:.4f}, k3={fixed_rate_constants['k3']:.4f}, "
                f"k_2={fixed_rate_constants['k_2']:.4f}"
            )
        else:
            print("Fitting both kinetic and amplitude parameters...")

        print(f"Data shape: {experimental_data.shape}")

        print(f"Number of parameters: {4 + 3 * self.n_wavelengths}")
        # Set up parameter bounds
        bounds = []
        parameter_to_fit = []
        fixed_parameters = {}
        amplitude_bounds_list = []
        bounds_rates = []

        # Rate constant bounds (now 4 rate constants)
        for key, bound in rate_bounds.items():
            if isinstance(bound, tuple):
                bounds.append(bound)
                parameter_to_fit.append(key)
                bounds_rates.append(bound)

            else:
                fixed_parameters[key] = bound

        # Amplitude bounds for each wavelength and state
        for key, bound in amplitude_bounds.items():
            if isinstance(bound, tuple):
                bounds.append(bound)
                amplitude_bounds_list.append(bound)
                if not fit_kinetics:
                    parameter_to_fit.append(key)
            else:
                fixed_parameters[key] = bound

        # Generate parameter combinations
        if sampling_method == "grid":
            param_combinations = self._generate_grid_samples(
                bounds_rates, n_samples_per_param
            )
        elif sampling_method == "random":
            total_samples = n_samples_per_param ** len(bounds_rates)
            param_combinations = self._generate_random_samples(
                bounds_rates, total_samples
            )
        else:
            raise ValueError("sampling_method must be 'grid' or 'random'")

        print("Parameter bounds:")
        for param, bound in zip(parameter_to_fit, bounds):
            print(f"  {param}: {bound}")
        print(f"Fixed parameters: {fixed_parameters}")

        if method == "differential_evolution":
            # Global optimization
            if fit_kinetics:
                print(f"Total parameter combinations: {len(param_combinations)}")
                # flip the list
                for params in param_combinations:
                    self.objective_function_sequential(
                        params,
                        experimental_data,
                        weights,
                        fixed_parameters,
                        parameter_to_fit,
                        amplitude_bounds_list,
                    )
                return
            else:
                result = differential_evolution(
                    self._amplitude_only_objective,
                    bounds,
                    args=(experimental_data, weights, fixed_rate_constants),
                    maxiter=maxiter,
                    popsize=15,
                    seed=42,
                    disp=True,
                )
        else:
            # Local optimization with multiple random starts
            best_result = None
            best_chi2 = np.inf

            for i in range(10):  # Try 10 random starting points
                # Generate random initial guess
                x0 = []
                for bound in bounds:
                    x0.append(np.random.uniform(bound[0], bound[1]))

                if fit_kinetics:
                    result = minimize(
                        self.objective_function,
                        x0,
                        args=(experimental_data, weights),
                        method="L-BFGS-B",
                        bounds=bounds,
                        options={"maxiter": maxiter},
                    )
                else:
                    result = minimize(
                        self._amplitude_only_objective,
                        x0,
                        args=(experimental_data, weights, fixed_rate_constants),
                        method="L-BFGS-B",
                        bounds=bounds,
                        options={"maxiter": maxiter},
                    )

                if result.fun < best_chi2:
                    best_chi2 = result.fun
                    best_result = result

            result = best_result
        self.populations = None
        if result.success:
            print("Fitting completed successfully!")
        else:
            print("Fitting failed!")
            print("Reason:", result.message)
            print("returned result:", result.x)

        # Extract fitted parameters
        fitted_params = result.x

        for key, value in zip(parameter_to_fit, fitted_params):
            if key in fixed_parameters:
                fixed_parameters[key] = value
            else:
                fixed_parameters[key] = value

        if fixed_rate_constants is not None:
            for key, value in fixed_rate_constants.items():
                fixed_parameters[key] = value
        print("Fitted parameters:")
        for key, value in fixed_parameters.items():
            print(f"  {key}: {value}")
        k_1 = fixed_parameters["k_1"]
        k2 = fixed_parameters["k2"]
        k3 = fixed_parameters["k3"]
        k_2 = fixed_parameters["k_2"]
        amplitudes = []
        for peak in self.wavelengths:
            amplitudes.append(fixed_parameters[f"A_GS({peak})"])
            amplitudes.append(fixed_parameters[f"A_EX({peak})"])
            amplitudes.append(fixed_parameters[f"A_P({peak})"])

        # Reshape amplitudes to match the expected input shape.
        print("Amplitudes length:", amplitudes)
        amplitudes = np.array(amplitudes).reshape(len(self.wavelengths), 3)

        # Calculate fitted populations and signal
        populations = self.solve_populations(k_1, k2, k3, k_2)
        fitted_signal = self.calculate_signal(populations, amplitudes)

        # Store results
        self.fitted_params = {
            "k_1": k_1,
            "k2": k2,
            "k3": k3,
            "k_2": k_2,
            "amplitudes": amplitudes,
            "chi_squared": result.fun,
            "success": True,
            "fit_type": "full" if fit_kinetics else "amplitudes_only",
        }
        self.fitted_populations = populations
        self.fitted_spectra = fitted_signal

        # Print results
        print("\nFitted Rate Constants:")
        if fit_kinetics:
            print(f"k_1 (EX->GS): {k_1:.4f} ps⁻¹ (τ = {1/k_1:.1f} ps)")
            print(f"k2 (EX->P): {k2:.4f} ps⁻¹ (τ = {1/k2:.1f} ps)")
            print(f"k3 (P->EX): {k3:.4f} ps⁻¹ (τ = {1/k3:.1f} ps)")
            print(f"k_2 (P->GS): {k_2:.4f} ps⁻¹ (τ = {1/k_2:.1f} ps)")
        else:
            print(f"k_1 (EX->GS): {k_1:.4f} ps⁻¹ (τ = {1/k_1:.1f} ps) [FIXED]")
            print(f"k2 (EX->P): {k2:.4f} ps⁻¹ (τ = {1/k2:.1f} ps) [FIXED]")
            print(f"k3 (P->EX): {k3:.4f} ps⁻¹ (τ = {1/k3:.1f} ps) [FIXED]")
            print(f"k_2 (P->GS): {k_2:.4f} ps⁻¹ (τ = {1/k_2:.1f} ps) [FIXED]")
        print(f"Chi-squared: {result.fun:.2e}")

        return self.fitted_params

    def _generate_grid_samples(self, bounds, n_samples_per_param):
        """Generate regular grid samples."""
        param_ranges = []
        for min_val, max_val in bounds:
            if n_samples_per_param == 1:
                param_ranges.append([0.5 * (min_val + max_val)])
            else:
                param_ranges.append(
                    np.logspace(
                        np.log10(min_val), np.log10(max_val), n_samples_per_param
                    )
                )

        # Generate all combinations
        combinations = list(product(*param_ranges))
        return combinations

    def _generate_random_samples(self, bounds, total_samples):
        """Generate random samples within bounds."""
        np.random.seed(42)  # For reproducibility
        combinations = []

        for _ in range(total_samples):
            sample = []
            for min_val, max_val in bounds:
                sample.append(np.random.uniform(min_val, max_val))
            combinations.append(tuple(sample))

        return combinations

    def plot_results(self, experimental_data, wavelengths_to_plot=None, save_path=None):
        """
        Plot fitting results.

        Parameters:
        -----------
        experimental_data : array
            Experimental kinetic traces [n_times x n_wavelengths]
        wavelengths_to_plot : list, optional
            Specific wavelengths to plot. If None, plots all.
        save_path : str, optional
            Path to save the figure
        """
        if self.fitted_params is None or not self.fitted_params["success"]:
            print("No successful fit to plot!")
            return

        if wavelengths_to_plot is None:
            wavelengths_to_plot = self.wavelengths

        # Find indices of wavelengths to plot
        plot_indices = [
            np.argmin(np.abs(self.wavelengths - w)) for w in wavelengths_to_plot
        ]

        # Determine figure name for CSV files
        figure_name = "three_state_model_results"
        if save_path:
            figure_name = os.path.splitext(os.path.basename(save_path))[0]

        fig, axes = plt.subplots(2, 2, figsize=(15, 10), dpi=300)

        # Plot 1: Population dynamics
        ax = axes[0, 0]

        # Prepare CSV data for population dynamics panel
        population_csv_data = {
            "Time_Delay_ps": self.time_delays,
            "Ground_State_Population": self.fitted_populations[:, 0],
            "Exciton_Population": self.fitted_populations[:, 1],
            "Polaron_Population": self.fitted_populations[:, 2],
        }
        save_panel_data_to_csv(population_csv_data, figure_name, "Population_Dynamics")

        ax.plot(
            self.time_delays,
            self.fitted_populations[:, 0],
            "b-",
            label="Ground State",
            linewidth=2,
        )
        ax.plot(
            self.time_delays,
            self.fitted_populations[:, 1],
            "r-",
            label="Exciton",
            linewidth=2,
        )
        ax.plot(
            self.time_delays,
            self.fitted_populations[:, 2],
            "g-",
            label="Polaron",
            linewidth=2,
        )
        ax.set_xlabel("Time Delay (ps)", fontsize=14, fontweight='bold')
        ax.set_ylabel("Population", fontsize=14, fontweight='bold')
        ax.set_title("Population Dynamics", fontsize=14, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=12)
        ax.legend(fontsize=11, frameon=True, shadow=True)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xscale("symlog")
        # Add panel label (a)
        ax.text(-0.08, 1.05, '(a)', transform=ax.transAxes,
                fontsize=18, fontweight='bold', va='top', ha='right')

        # Plot 2: Rate constants table and spectral amplitudes
        ax = axes[0, 1]
        ax.axis("off")  # Turn off axis

        # Add panel label (b)
        ax.text(-0.05, 1.05, '(b)', transform=ax.transAxes,
                fontsize=18, fontweight='bold', va='top', ha='right')

        # Create rate constants table at top
        k_1 = self.fitted_params["k_1"]
        k2 = self.fitted_params["k2"]
        k3 = self.fitted_params["k3"]
        k_2 = self.fitted_params["k_2"]
        
        rate_table_data = [
            ["k₁ (EX→GS)", f"{k_1:.4f} ps⁻¹", f"{1/k_1:.2f} ps"],
            ["k₂ (EX→P)", f"{k2:.4f} ps⁻¹", f"{1/k2:.2f} ps"],
            ["k₃ (P→EX)", f"{k3:.4f} ps⁻¹", f"{1/k3:.2f} ps"],
            ["k₋₂ (P→GS)", f"{k_2:.4f} ps⁻¹", f"{1/k_2:.2f} ps"],
        ]
        
        rate_headers = ["Rate Constant", "Value", "Lifetime"]
        
        # Create rate constants table
        rate_table = ax.table(
            cellText=rate_table_data,
            colLabels=rate_headers,
            cellLoc="center",
            loc="upper center",
            bbox=[0, 0.7, 1, 0.28],
        )
        
        rate_table.auto_set_font_size(False)
        rate_table.set_fontsize(11)
        rate_table.scale(1, 2)
        
        # Style header row for rate constants
        for i in range(len(rate_headers)):
            rate_table[(0, i)].set_facecolor("#B0C4DE")
            rate_table[(0, i)].set_text_props(weight="bold", fontsize=12)
        
        # Color code the rate constant rows
        colors_rates = ["#FFE4E1", "#E0FFFF", "#F0FFF0", "#FFF8DC"]
        for i in range(1, len(rate_table_data) + 1):
            for j in range(len(rate_headers)):
                rate_table[(i, j)].set_facecolor(colors_rates[i-1])

        # Create table data for fitted amplitudes
        amplitudes = self.fitted_params["amplitudes"]

        # Prepare table data
        table_data = []
        headers = ["Wavelength (cm⁻¹)", "A_GS", "A_EX", "A_P"]

        # Prepare CSV data for amplitudes table
        amplitudes_csv_data = {
            "Wavelength_cm_inv": self.wavelengths,
            "A_GS": [amp[0] for amp in amplitudes],
            "A_EX": [amp[1] for amp in amplitudes],
            "A_P": [amp[2] for amp in amplitudes],
        }
        save_panel_data_to_csv(
            amplitudes_csv_data, figure_name, "Fitted_Spectral_Amplitudes"
        )

        # Add data rows - use subset of wavelengths if too many
        n_wavelengths_to_show = min(10, len(self.wavelengths))
        step = max(1, len(self.wavelengths) // n_wavelengths_to_show)

        for i in range(0, len(self.wavelengths), step):
            if len(table_data) >= n_wavelengths_to_show:
                break
            wavelength = self.wavelengths[i]
            amp_gs, amp_ex, amp_p = amplitudes[i]
            table_data.append(
                [f"{wavelength:.0f}", f"{amp_gs:.4f}", f"{amp_ex:.4f}", f"{amp_p:.4f}"]
            )

        # Create amplitudes table below rate constants
        table = ax.table(
            cellText=table_data,
            colLabels=headers,
            cellLoc="center",
            loc="lower center",
            bbox=[0, 0, 1, 0.65],
        )

        # Style the table
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1, 1.5)

        # Style header row
        for i in range(len(headers)):
            table[(0, i)].set_facecolor("#E6E6FA")
            table[(0, i)].set_text_props(weight="bold")

        # Color code the amplitude columns
        for i in range(1, len(table_data) + 1):
            table[(i, 1)].set_facecolor("#FFE4E1")  # Light pink for A_GS (bleach)
            table[(i, 2)].set_facecolor("#E0FFFF")  # Light cyan for A_EX
            table[(i, 3)].set_facecolor("#F0FFF0")  # Light green for A_P

        #ax.set_title("Fitted Spectral Amplitudes", fontweight="bold", pad=20)

        # Plot 3: Kinetic traces comparison
        ax = axes[1, 0]
        colors = plt.cm.viridis(np.linspace(0, 1, len(plot_indices)))

        # Prepare CSV data for kinetic traces comparison
        kinetic_csv_data = {"Time_Delay_ps": self.time_delays}

        for i, idx in enumerate(plot_indices):
            actual_wavelength = self.wavelengths[idx]

            # Add data for this wavelength to CSV
            kinetic_csv_data[f"Experimental_{actual_wavelength:.0f}_cm_inv"] = (
                experimental_data[:, idx]
            )
            kinetic_csv_data[f"Fitted_{actual_wavelength:.0f}_cm_inv"] = (
                self.fitted_spectra[:, idx]
            )

            ax.plot(
                self.time_delays,
                experimental_data[:, idx],
                "o",
                color=colors[i],
                label=f"{actual_wavelength:.0f} cm⁻¹ (exp)",
                markersize=4,
                alpha=0.7,
            )
            ax.plot(
                self.time_delays,
                self.fitted_spectra[:, idx],
                "-",
                color=colors[i],
                linewidth=2,
                alpha=0.9,
            )

        save_panel_data_to_csv(
            kinetic_csv_data, figure_name, "Kinetic_Traces_Comparison"
        )

        ax.set_xlabel("Time Delay (ps)", fontsize=14, fontweight='bold')
        ax.set_ylabel("ΔOD", fontsize=14, fontweight='bold')
        ax.set_title("Kinetic Traces: Experiment vs Fit", fontsize=14, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=12)
        ax.legend(fontsize=10, frameon=True, shadow=True)
        ax.grid(True, alpha=0.3, linestyle='--')
        ax.set_xscale("symlog")
        # Add panel label (c)
        ax.text(-0.08, 1.05, '(c)', transform=ax.transAxes,
                fontsize=18, fontweight='bold', va='top', ha='right')

        # Plot 4: Inferred state IR spectra
        ax = axes[1, 1]
        wavelengths_array = np.arange(1250, 1600, 1)  # cm-1 for IR spectra)
        gs_IR, ex_IR, p_IR = (
            np.zeros(len(wavelengths_array)),
            np.zeros(len(wavelengths_array)),
            np.zeros(len(wavelengths_array)),
        )
        sigma = 5  # Standard deviation for Gaussian smoothing
        n_traces = len(self.wavelengths)

        if self.fitted_populations is not None and self.fitted_params is not None:
            amplitudes = self.fitted_params["amplitudes"]  # [n_wavelengths x 3]

            # Calculate individual state contributions for each wavelength
            for i in range(n_traces):
                if self.wavelengths[i] == 1308 or self.wavelengths[i] == 1568:
                    continue
                # Get amplitudes for this wavelength
                amp_gs, amp_ex, amp_p = amplitudes[i]
                gs_IR = gs_IR + amp_gs * np.exp(
                    -0.5 * ((wavelengths_array - self.wavelengths[i]) / sigma) ** 2
                )
                ex_IR = ex_IR + amp_ex * np.exp(
                    -0.5 * ((wavelengths_array - self.wavelengths[i]) / sigma) ** 2
                )
                p_IR = p_IR + amp_p * np.exp(
                    -0.5 * ((wavelengths_array - self.wavelengths[i]) / sigma) ** 2
                )

        # Prepare CSV data for inferred state spectra
        state_spectra_csv_data = {
            "Wavelength_cm_inv": wavelengths_array,
            "Ground_State_Spectrum": gs_IR,
            "Exciton_Spectrum": ex_IR,
            "Polaron_Spectrum": p_IR,
        }
        save_panel_data_to_csv(
            state_spectra_csv_data, figure_name, "Inferred_State_IR_Spectra"
        )

        ax.plot(wavelengths_array, gs_IR, label="Ground State", color="blue", alpha=0.7, linewidth=2)
        ax.plot(wavelengths_array, ex_IR, label="Excited State", color="red", alpha=0.7, linewidth=2)
        ax.plot(wavelengths_array, p_IR, label="Polaron", color="green", alpha=0.7, linewidth=2)
        ax.legend(loc="upper right", fontsize=11, frameon=True, shadow=True)
        ax.set_xlabel("wavelength (cm⁻¹)", fontsize=14, fontweight='bold')
        ax.set_ylabel("ΔOD", fontsize=14, fontweight='bold')
        ax.set_title("Inferred State IR Spectra", fontsize=14, fontweight='bold')
        ax.tick_params(axis='both', which='major', labelsize=12)
        ax.grid(True, alpha=0.3, linestyle='--')
        # Add panel label (d)
        ax.text(-0.08, 1.05, '(d)', transform=ax.transAxes,
                fontsize=18, fontweight='bold', va='top', ha='right')

        # Add comprehensive figure caption
        # caption_text = (
        #     f"Three-state kinetic model fitting results for transient IR spectroscopy. "
        #     f"(a) Population dynamics of the three states (Ground State, Exciton, and Polaron) as a function of time delay. "
        #     f"(b) Top: Fitted rate constants with corresponding lifetimes for all transitions (k₁: EX→GS, k₂: EX→P, k₃: P→EX, k₋₂: P→GS). "
        #     f"Bottom: Selected spectral amplitudes (A_GS, A_EX, A_P) at representative wavelengths. "
        #     f"(c) Comparison of experimental kinetic traces (markers) and fitted model (solid lines) at selected wavelengths, "
        #     f"demonstrating the quality of the fit across the spectral range. "
        #     f"(d) Inferred IR absorption spectra for each state, reconstructed from the fitted spectral amplitudes using Gaussian smoothing (σ = 5 cm⁻¹). "
        #     f"The model describes photoexcitation dynamics: EX ⇄ P ⇄ GS."
        # )
        
        # Add caption below the figure
        fig.text(0.5, -0.02, caption_text, ha='center', fontsize=10, 
                 wrap=True, style='italic', multialignment='left')

        plt.tight_layout()
        # Adjust layout to accommodate caption
        plt.subplots_adjust(bottom=0.08)

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"Figure saved to: {save_path}")
            
            # Also save caption as a separate text file
            caption_file = save_path.replace('.png', '_caption.txt').replace('.pdf', '_caption.txt')
            with open(caption_file, 'w', encoding='utf-8') as f:
                f.write("Figure Caption:\n")
                f.write("=" * 80 + "\n\n")
                f.write(caption_text)
                f.write("\n\n" + "=" * 80 + "\n")
                f.write(f"\nFitted Rate Constants:\n")
                f.write(f"  k₁ (EX→GS): {self.fitted_params['k_1']:.4f} ps⁻¹ (τ = {1/self.fitted_params['k_1']:.2f} ps)\n")
                f.write(f"  k₂ (EX→P):  {self.fitted_params['k2']:.4f} ps⁻¹ (τ = {1/self.fitted_params['k2']:.2f} ps)\n")
                f.write(f"  k₃ (P→EX):  {self.fitted_params['k3']:.4f} ps⁻¹ (τ = {1/self.fitted_params['k3']:.2f} ps)\n")
                f.write(f"  k₋₂ (P→GS): {self.fitted_params['k_2']:.4f} ps⁻¹ (τ = {1/self.fitted_params['k_2']:.2f} ps)\n")
                f.write(f"\nChi-squared: {self.fitted_params['chi_squared']:.4e}\n")
            print(f"Caption saved to: {caption_file}")

        # plt.show()

    def test_model(self, k_1, k2, k3, k_2, amplitudes=None, plot_results=True):
        """
        Test the model with given parameters to evaluate starting points.

        Parameters:
        -----------
        k_1, k2, k3, k_2 : float
            Rate constants to test (ps^-1)
            k_1: EX -> GS recombination
            k2: EX -> P charge separation
            k3: P -> EX back reaction
            k_2: P -> GS direct recombination
        amplitudes : array, optional
            Spectral amplitudes [n_wavelengths x 3]. If None, uses simple defaults.
        plot_results : bool
            Whether to plot the test results

        Returns:
        --------
        test_results : dict
            Dictionary containing populations, signal, and time constants
        """
        print("Testing model with parameters:")
        print(f"k_1 (EX->GS): {k_1:.4f} ps⁻¹ (τ = {1/k_1:.1f} ps)")
        print(f"k2 (EX->P): {k2:.4f} ps⁻¹ (τ = {1/k2:.1f} ps)")
        print(f"k3 (P->EX): {k3:.4f} ps⁻¹ (τ = {1/k3:.1f} ps)")
        print(f"k_2 (P->GS): {k_2:.4f} ps⁻¹ (τ = {1/k_2:.1f} ps)")

        # Calculate population dynamics
        populations = self.solve_populations(k_1, k2, k3, k_2)

        # Use default amplitudes if not provided
        if amplitudes is None:
            amplitudes = np.zeros((self.n_wavelengths, 3))
            # Simple defaults: GS bleach, EX absorption, P absorption
            for i in range(self.n_wavelengths):
                amplitudes[i, 0] = -0.01  # Ground state bleach (negative)
                amplitudes[i, 1] = 0.005  # Exciton absorption (positive)
                amplitudes[i, 2] = 0.008  # Polaron absorption (positive)

        # Calculate signal
        signal = self.calculate_signal(populations, amplitudes)

        # Calculate time constants
        time_constants = {
            "tau_EX_to_GS": 1 / k_1,
            "tau_EX_to_P": 1 / k2,
            "tau_P_to_GS": 1 / k3,
            "tau_EX_total": 1 / (k_1 + k2),
            "branching_ratio_EX_to_P": k2 / (k_1 + k2),
            "branching_ratio_EX_to_GS": k_1 / (k_1 + k2),
        }

        test_results = {
            "populations": populations,
            "signal": signal,
            "amplitudes": amplitudes,
            "time_constants": time_constants,
            "rate_constants": {"k_1": k_1, "k2": k2, "k3": k3, "k_2": k_2},
        }

        if plot_results:
            self._plot_test_results(test_results)

        return test_results

    def _plot_test_results(self, test_results):
        """Plot test results for model evaluation."""
        populations = test_results["populations"]
        signal = test_results["signal"]
        amplitudes = test_results["amplitudes"]
        time_constants = test_results["time_constants"]

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))

        # Plot 1: Population dynamics
        ax = axes[0, 0]
        ax.plot(
            self.time_delays, populations[:, 0], "b-", label="Ground State", linewidth=2
        )
        ax.plot(self.time_delays, populations[:, 1], "r-", label="Exciton", linewidth=2)
        ax.plot(self.time_delays, populations[:, 2], "g-", label="Polaron", linewidth=2)
        ax.set_xlabel("Time Delay (ps)")
        ax.set_ylabel("Population")
        ax.set_title("Test Population Dynamics")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xscale("symlog")

        # Add time constants as text
        text_str = f"τ_EX = {time_constants['tau_EX_total']:.1f} ps\n"
        text_str += (
            f"Branch ratio (EX→P): {time_constants['branching_ratio_EX_to_P']:.2f}"
        )
        ax.text(
            0.05,
            0.95,
            text_str,
            transform=ax.transAxes,
            verticalalignment="top",
            bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.8),
        )

        # Plot 2: Species associated spectra
        ax = axes[0, 1]
        ax.plot(
            self.wavelengths, amplitudes[:, 0], "b-", label="Ground State", linewidth=2
        )
        ax.plot(self.wavelengths, amplitudes[:, 1], "r-", label="Exciton", linewidth=2)
        ax.plot(self.wavelengths, amplitudes[:, 2], "g-", label="Polaron", linewidth=2)
        ax.set_xlabel("Wavelength (cm⁻¹)")
        ax.set_ylabel("Amplitude")
        ax.set_title("Test Species Associated Spectra")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.axhline(y=0, color="black", linestyle="--", alpha=0.5)

        # Plot 3: Simulated kinetic traces (subset of wavelengths)
        ax = axes[1, 0]
        n_traces = min(5, self.n_wavelengths)
        indices = np.linspace(0, self.n_wavelengths - 1, n_traces, dtype=int)
        colors = plt.cm.viridis(np.linspace(0, 1, n_traces))

        for i, idx in enumerate(indices):
            actual_wavelength = self.wavelengths[idx]
            ax.plot(
                self.time_delays,
                signal[:, idx],
                "o-",
                color=colors[i],
                label=f"{actual_wavelength:.0f} cm⁻¹",
                markersize=3,
                linewidth=2,
            )

        ax.set_xlabel("Time Delay (ps)")
        ax.set_ylabel("ΔOD (simulated)")
        ax.set_title("Test Kinetic Traces")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xscale("symlog")

        # Plot 4: State contributions over time
        ax = axes[1, 1]
        # Show relative contributions to signal at middle wavelength
        mid_idx = len(self.wavelengths) // 2
        contributions = np.zeros((len(self.time_delays), 3))
        for i in range(3):
            contributions[:, i] = populations[:, i] * amplitudes[mid_idx, i]

        ax.plot(
            self.time_delays,
            contributions[:, 0],
            "b-",
            label="GS contribution",
            linewidth=2,
        )
        ax.plot(
            self.time_delays,
            contributions[:, 1],
            "r-",
            label="EX contribution",
            linewidth=2,
        )
        ax.plot(
            self.time_delays,
            contributions[:, 2],
            "g-",
            label="P contribution",
            linewidth=2,
        )
        ax.plot(
            self.time_delays,
            np.sum(contributions, axis=1),
            "k--",
            label="Total signal",
            linewidth=2,
        )

        ax.set_xlabel("Time Delay (ps)")
        ax.set_ylabel("Signal Contribution")
        ax.set_title(f"State Contributions at {self.wavelengths[mid_idx]:.0f} cm⁻¹")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xscale("symlog")
        ax.axhline(y=0, color="black", linestyle="--", alpha=0.3)

        plt.tight_layout()
        plt.savefig("test_model_results.png", dpi=300, bbox_inches="tight")
        plt.show()

        # Print summary
        print("\nTest Results Summary:")
        print("=" * 40)
        for key, value in time_constants.items():
            if "tau" in key:
                print(f"{key}: {value:.1f} ps")
            elif "branching" in key:
                print(f"{key}: {value:.3f}")
        print("=" * 40)

    def calculate_time_constants(self):
        """
        Calculate characteristic time constants from rate constants.

        Returns:
        --------
        time_constants : dict
            Dictionary with various time constants
        """
        if self.fitted_params is None or not self.fitted_params["success"]:
            return None

        k_1 = self.fitted_params["k_1"]
        k2 = self.fitted_params["k2"]
        k3 = self.fitted_params["k3"]
        k_2 = self.fitted_params["k_2"]

        time_constants = {
            "tau_EX_to_GS": 1 / k_1,
            "tau_EX_to_P": 1 / k2,
            "tau_P_to_EX": 1 / k3,
            "tau_P_to_GS": 1 / k_2,
            "tau_EX_total": 1 / (k_1 + k2),  # Total exciton lifetime
            "tau_P_total": 1 / (k3 + k_2),  # Total polaron lifetime
            "branching_ratio_EX_to_P": k2 / (k_1 + k2),  # Fraction going to polaron
            "branching_ratio_EX_to_GS": k_1 / (k_1 + k2),  # Fraction returning to GS
            "branching_ratio_P_to_EX": k3
            / (k3 + k_2),  # Fraction going back to exciton
            "branching_ratio_P_to_GS": k_2
            / (k3 + k_2),  # Fraction going to ground state
        }

        return time_constants


def main():
    """
    Example usage of the three-state kinetic model.
    """
    # Load experimental data
    filepath = r"c:\one_drive_epfl\OneDrive - epfl.ch\IDTBT_work\IRspectrumELI\calcresults\kinetic_model\raw_IR_spectra.csv"

    # =========================
    # USER CONFIGURATION
    # =========================

    # Test mode settings
    RUN_TEST_MODE = True  # Set to True to test model before fitting

    # Test parameters (initial guesses for rate constants in ps^-1)
    test_k_1 = 0.05  # EX -> GS recombination (~20 ps)
    test_k2 = 0.01  # EX -> P charge separation (~100 ps)
    test_k3 = 0.001  # P -> EX back reaction (~1000 ps)
    test_k_2 = 0.005  # P -> GS direct recombination (~200 ps)

    # Fitting settings
    RUN_FITTING = True  # Set to True to run full fitting after test

    # Fitting mode options
    FIT_KINETICS = True  # If True, fit both kinetics and amplitudes
    # If False, only fit amplitudes with fixed kinetics

    # Fixed rate constants (used only when FIT_KINETICS = False)
    FIXED_RATE_CONSTANTS = {
        "k_1": 0.05,  # EX -> GS recombination (ps^-1)
        "k2": 0.01,  # EX -> P charge separation (ps^-1)
        "k3": 0.001,  # P -> EX back reaction (ps^-1)
        "k_2": 0.005,  # P -> GS direct recombination (ps^-1)
    }

    # =========================

    try:
        print("Loading transient IR data...")
        time_delays, wavelengths, data_matrix = read_transient_ir_data(filepath)

        # Filter data for analysis
        time_range = (0, 3000)  # ps
        wavelength_range = (1250, 1650)  # cm-1

        # Apply time filtering
        if time_range is not None:
            time_mask = (time_delays >= time_range[0]) & (time_delays <= time_range[1])
            time_delays = time_delays[time_mask]
            data_matrix = data_matrix[time_mask, :]

        # Apply wavelength filtering
        if wavelength_range is not None:
            wave_mask = (wavelengths >= wavelength_range[0]) & (
                wavelengths <= wavelength_range[1]
            )
            wavelengths = wavelengths[wave_mask]
            data_matrix = data_matrix[:, wave_mask]

        print(f"Filtered data shape: {data_matrix.shape}")
        print(f"Time range: {time_delays.min():.1f} to {time_delays.max():.1f} ps")
        print(
            f"Wavelength range: {wavelengths.min():.1f} to {wavelengths.max():.1f} cm⁻¹"
        )

        # Initialize the kinetic model
        model = ThreeStateKineticModel(wavelengths, time_delays)

        # Run test mode if enabled
        if RUN_TEST_MODE:
            print("\n" + "=" * 60)
            print("RUNNING TEST MODE")
            print("=" * 60)

            # Test the model with initial parameters
            model.test_model(
                k_1=test_k_1, k2=test_k2, k3=test_k3, k_2=test_k_2, plot_results=True
            )

            print("\nTest completed! Review the plots to evaluate:")
            print("1. Do the population dynamics look reasonable?")
            print("2. Are the time constants in the expected range?")
            print("3. Do the simulated kinetic traces have the right behavior?")
            print("\nAdjust test parameters above if needed before fitting.")

            # Ask user if they want to continue with fitting
            if RUN_FITTING:
                response = input("\nProceed with fitting? (y/n): ").lower().strip()
                if response != "y":
                    print("Fitting cancelled. Adjust parameters and re-run.")
                    return

        # Run fitting if enabled
        if RUN_FITTING:
            print("\n" + "=" * 60)
            print("RUNNING FULL MODEL FITTING")
            print("=" * 60)

            # Use test parameters as starting hints for bounds
            if RUN_TEST_MODE:
                # Set bounds based on test parameters (±1 order of magnitude)
                rate_min = min(test_k_1, test_k2, test_k3) / 10
                rate_max = max(test_k_1, test_k2, test_k3) * 10
                rate_bounds = (max(1e-6, rate_min), min(1.0, rate_max))
                print(f"Using adaptive rate bounds: {rate_bounds}")
            else:
                rate_bounds = (1e-6, 1.0)

            # Fit the model
            if FIT_KINETICS:
                fit_result = model.fit_model(
                    data_matrix,
                    method="differential_evolution",
                    rate_bounds=rate_bounds,
                    amplitude_bounds=(-0.1, 0.1),
                    maxiter=100,
                    fit_kinetics=True,
                )
            else:
                print("\nFitting amplitudes only with fixed kinetics:")
                print(f"k_1 = {FIXED_RATE_CONSTANTS['k_1']:.4f} ps⁻¹")
                print(f"k2 = {FIXED_RATE_CONSTANTS['k2']:.4f} ps⁻¹")
                print(f"k3 = {FIXED_RATE_CONSTANTS['k3']:.4f} ps⁻¹")

                fit_result = model.fit_model(
                    data_matrix,
                    method="differential_evolution",
                    amplitude_bounds=(-0.1, 0.1),
                    maxiter=100,
                    fit_kinetics=False,
                    fixed_rate_constants=FIXED_RATE_CONSTANTS,
                )

            if fit_result["success"]:
                # Calculate time constants
                time_constants = model.calculate_time_constants()

                print("\nFitted Time Constants:")
                for key, value in time_constants.items():
                    if "tau" in key:
                        print(f"{key}: {value:.1f} ps")
                    else:
                        print(f"{key}: {value:.3f}")

                # Plot results for specific wavelengths
                wavelengths_to_plot = [1291, 1394, 1575, 1582]  # Key wavelengths
                model.plot_results(
                    data_matrix,
                    wavelengths_to_plot=wavelengths_to_plot,
                    save_path="three_state_kinetic_fit.png",
                )

                # Compare with test parameters if test was run
                if RUN_TEST_MODE:
                    print("\n" + "=" * 40)
                    print("COMPARISON: TEST vs FITTED PARAMETERS")
                    print("=" * 40)
                    print("Parameter        Test      Fitted    Ratio")
                    print("-" * 45)
                    print(
                        f"k_1 (ps⁻¹)     {test_k_1:.4f}   {fit_result['k_1']:.4f}   {fit_result['k_1']/test_k_1:.2f}"
                    )
                    print(
                        f"k2 (ps⁻¹)      {test_k2:.4f}   {fit_result['k2']:.4f}   {fit_result['k2']/test_k2:.2f}"
                    )
                    print(
                        f"k3 (ps⁻¹)      {test_k3:.4f}   {fit_result['k3']:.4f}   {fit_result['k3']/test_k3:.2f}"
                    )
                    print("-" * 45)
                    test_tau_ex = 1 / (test_k_1 + test_k2)
                    fitted_tau_ex = time_constants["tau_EX_total"]
                    print(
                        f"τ_EX (ps)       {test_tau_ex:.1f}     {fitted_tau_ex:.1f}     {fitted_tau_ex/test_tau_ex:.2f}"
                    )

            else:
                print("Fitting failed. Try adjusting parameters or data range.")
                if RUN_TEST_MODE:
                    print(
                        "Consider modifying the test parameters based on the test results."
                    )

    except Exception as e:
        print(f"Error: {e}")
        print("Please check the file path and format.")


if __name__ == "__main__":
    main()
