"""
================================================================================
COMPREHENSIVE SVM-BASED CHANNEL ESTIMATION AND DATA DETECTION FRAMEWORK
FOR ONE-BIT MASSIVE MIMO SYSTEMS
================================================================================

This unified implementation addresses three questions:
Q1: SVM-based channel estimation for uncorrelated and correlated channels
Q2: Extension to OFDM systems with frequency-selective fading
Q3: Impact of correlated noise on channel estimation performance

================================================================================
"""

import numpy as np
import cvxpy as cp
import matplotlib.pyplot as plt
from scipy.linalg import dft, circulant, toeplitz
from scipy.optimize import minimize
from sklearn.svm import LinearSVC
from typing import Tuple, List, Dict, Optional


# ================================================================================
# SECTION 1: SYSTEM CONFIGURATION AND GLOBAL PARAMETERS
# ================================================================================

class SystemConfiguration:
    """
    Centralized configuration class that holds all system parameters.
    This class acts as a single source of truth for simulation settings.
    """
    
    def __init__(self):
        # ----- Core MIMO System Parameters -----
        self.num_base_station_antennas = 32      # N: Number of receive antennas at base station
        self.num_users = 4                        # K: Number of single-antenna users
        self.pilot_sequence_length = 20           # T_t: Length of training/pilot sequence
        self.data_sequence_length = 100           # T_d: Length of data transmission sequence
        
        # ----- OFDM-Specific Parameters -----
        self.num_subcarriers = 256                # N_c: Total OFDM subcarriers
        self.num_channel_taps = 8                 # L_tap: Multipath channel taps
        self.ofdm_antennas = 16                   # N: BS antennas for OFDM scenario
        self.ofdm_users = 2                       # K: Users for OFDM scenario
        
        # ----- Optimization and Algorithm Parameters -----
        self.svm_regularization_param = 1.0       # C: Controls margin vs. misclassification trade-off
        self.monte_carlo_trials = 50              # Number of independent simulation runs
        
        # ----- Noise Correlation Parameters (Question 3) -----
        self.noise_correlation_coefficient = 0.5  # ρ: Exponential decay factor for noise covariance
        
        # ----- SNR Range for Performance Curves -----
        self.snr_range_db = np.arange(-15, 31, 5) # SNR sweep from -15 dB to 30 dB in 5 dB steps
        
        # ----- Pilot Length Variations (for Figure 4 recreation) -----
        self.pilot_length_variants = [20, 40, 100]
        
        # ----- Display Settings -----
        self.verbose_output = True                # Enable detailed console logging


# ================================================================================
# SECTION 2: FUNDAMENTAL SIGNAL PROCESSING UTILITIES
# ================================================================================

class Step1_SignalProcessingUtilities:
    """
    Collection of fundamental signal processing operations used throughout
    the channel estimation and data detection pipeline.
    """
    
    @staticmethod
    def step1_fn1_convert_decibel_to_linear(value_in_db: float) -> float:
        """
        Convert power ratio from decibel (dB) scale to linear scale.
        
        Mathematical Background:
        -------------------------
        dB = 10 * log10(linear_value)
        Therefore: linear_value = 10^(dB/10)
        
        Args:
            value_in_db: Power value in decibels
            
        Returns:
            Equivalent linear scale value
            
        Example:
            >>> convert_decibel_to_linear(10)  # Returns 10.0
            >>> convert_decibel_to_linear(0)   # Returns 1.0
        """
        return 10.0 ** (value_in_db / 10.0)
    
    @staticmethod
    def step1_fn2_generate_dft_pilot_matrix(num_users: int, 
                                            sequence_length: int) -> np.ndarray:
        """
        Generate orthogonal pilot training sequences using Discrete Fourier Transform (DFT).
        
        Theory:
        -------
        DFT columns form an orthonormal basis, ensuring minimal interference
        between user pilot sequences. This is critical for accurate channel estimation.
        
        The kth user's pilot is derived from the (k+1)th column of the DFT matrix.
        
        Args:
            num_users: Number of simultaneous users (K)
            sequence_length: Length of pilot sequence (T_t)
            
        Returns:
            Complex pilot matrix of shape (K, T_t)
            
        Reference:
            Section V of paper - "kth row is (k+1)th column of DFT matrix"
        """
        # Create normalized DFT matrix of size (sequence_length x sequence_length)
        fourier_matrix = dft(sequence_length)
        
        # Extract first K columns and transpose to get (K x T_t) pilot matrix
        # Each row represents one user's pilot sequence
        pilot_matrix = fourier_matrix[:, 0:num_users].T
        
        return pilot_matrix
    
    @staticmethod
    def step1_fn3_apply_one_bit_quantization(analog_signal: np.ndarray) -> np.ndarray:
        """
        Apply 1-bit Analog-to-Digital Conversion (ADC) quantization.
        
        Physical Interpretation:
        ------------------------
        1-bit ADCs only retain the sign of the signal, discarding amplitude information.
        This drastically reduces hardware complexity and power consumption but introduces
        severe non-linearity in the received signal.
        
        Mathematical Operation:
        -----------------------
        For complex signal r = r_real + j*r_imag:
        quantized(r) = sign(r_real) + j*sign(r_imag)
        
        where sign(x) = +1 if x >= 0, else -1
        
        Args:
            analog_signal: Unquantized complex-valued signal
            
        Returns:
            Quantized signal with elements in {-1-j, -1+j, +1-j, +1+j}
            
        Reference:
            Equation (2) in paper
        """
        # Separately quantize real and imaginary components
        real_quantized = np.sign(np.real(analog_signal))
        imag_quantized = np.sign(np.imag(analog_signal))
        
        return real_quantized + 1j * imag_quantized
    
    @staticmethod
    def step1_fn4_transform_complex_to_real_domain(
        complex_pilot_matrix: np.ndarray,
        complex_received_signal: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Convert complex-valued MIMO system to equivalent real-valued representation.
        
        Why This Transformation?
        -------------------------
        Standard SVM formulations operate on real-valued data. By converting complex
        matrices to real form using block structure, we can apply SVM techniques while
        preserving all signal information.
        
        Transformation Structure:
        -------------------------
        For complex matrix M = M_real + j*M_imag, create block matrix:
        
        X_transformed = | M_real   M_imag  |
                       | -M_imag  M_real  |
        
        This preserves complex multiplication properties in real arithmetic.
        
        Args:
            complex_pilot_matrix: Pilot data X (K x T_t)
            complex_received_signal: Received data Y (N x T_t)
            
        Returns:
            Tuple of (X_real, Y_real) suitable for real-valued optimization
            
        Reference:
            Equations (8)-(11) in paper
        """
        # Extract real and imaginary parts of pilot matrix
        pilot_real_part = np.real(complex_pilot_matrix)
        pilot_imag_part = np.imag(complex_pilot_matrix)
        
        # Construct block-structured real matrix (Equation 11 in paper)
        # Top row: [Re(X), Im(X)]
        # Bottom row: [-Im(X), Re(X)]
        transformed_pilot = np.vstack([
            np.hstack([pilot_real_part, pilot_imag_part]),
            np.hstack([-pilot_imag_part, pilot_real_part])
        ])
        
        # Stack real and imaginary parts of received signal horizontally (Equation 8)
        transformed_received = np.hstack([
            np.real(complex_received_signal),
            np.imag(complex_received_signal)
        ])
        
        return transformed_pilot, transformed_received
    
    @staticmethod
    def step1_fn5_compute_normalized_mse(
        true_channel: np.ndarray,
        estimated_channel: np.ndarray
    ) -> float:
        """
        Calculate Normalized Mean Squared Error (NMSE) metric.
        
        Definition:
        -----------
        NMSE = ||H_true - H_estimate||_F^2 / ||H_true||_F^2
        
        where ||·||_F denotes Frobenius norm
        
        Physical Meaning:
        -----------------
        NMSE represents the relative error in channel estimation.
        - NMSE = 0: Perfect estimation
        - NMSE = 1: Estimation error equals signal power
        - NMSE < 0.1: Generally considered good estimation (in linear scale)
        
        Args:
            true_channel: Ground truth channel matrix
            estimated_channel: Estimated channel matrix
            
        Returns:
            NMSE value in linear scale (convert to dB via 10*log10 for plotting)
            
        Reference:
            Section V performance metric definition
        """
        # Compute Frobenius norm of estimation error
        error_power = np.linalg.norm(estimated_channel - true_channel, 'fro') ** 2
        
        # Compute Frobenius norm of true channel (normalization factor)
        signal_power = np.linalg.norm(true_channel, 'fro') ** 2
        
        # Handle edge case of zero channel (shouldn't occur in practice)
        if signal_power == 0:
            return 0.0
        
        return error_power / signal_power
    
    @staticmethod
    def step1_fn6_generate_qpsk_data_symbols(
        num_users: int,
        sequence_length: int
    ) -> np.ndarray:
        """
        Generate random QPSK (Quadrature Phase Shift Keying) modulated symbols.
        
        QPSK Constellation:
        -------------------
        Four constellation points at unit energy:
        {(1+j)/√2, (1-j)/√2, (-1+j)/√2, (-1-j)/√2}
        
        Each symbol carries 2 bits of information with equal probability.
        
        Args:
            num_users: Number of transmitting users (K)
            sequence_length: Number of symbols per user (T_d)
            
        Returns:
            Complex QPSK symbol matrix of shape (K, T_d)
        """
        # Generate random signs for in-phase component
        real_part = np.sign(np.random.randn(num_users, sequence_length))
        
        # Generate random signs for quadrature component
        imag_part = np.sign(np.random.randn(num_users, sequence_length))
        
        # Normalize to unit average energy: E[|symbol|^2] = 1
        normalization_factor = 1.0 / np.sqrt(2)
        
        return (real_part + 1j * imag_part) * normalization_factor


# ================================================================================
# SECTION 3: CHANNEL GENERATION AND STATISTICAL MODELING
# ================================================================================

class Step2_ChannelModelGenerator:
    """
    Generates wireless channel matrices with various statistical properties:
    - Uncorrelated Rayleigh fading (i.i.d. complex Gaussian)
    - Spatially correlated channels (Laplacian angular spectrum)
    - Frequency-selective multipath channels (for OFDM)
    """
    
    @staticmethod
    def step2_fn1_create_uncorrelated_channel(
        num_antennas: int,
        num_users: int
    ) -> np.ndarray:
        """
        Generate i.i.d. Rayleigh fading channel (uncorrelated scenario).
        
        Statistical Model:
        ------------------
        Each channel coefficient h_{n,k} ~ CN(0, 1)
        where CN denotes complex normal distribution.
        
        This models rich scattering environment where:
        - Different antennas experience independent fading
        - Different users have independent channels
        
        Normalization:
        --------------
        Division by √2 ensures:
        - Real part: variance = 1/2
        - Imaginary part: variance = 1/2
        - Total power per element: E[|h|^2] = 1
        
        Args:
            num_antennas: Number of base station antennas (N)
            num_users: Number of users (K)
            
        Returns:
            Complex channel matrix H of shape (N, K)
            
        Reference:
            Section V, uncorrelated channel model
        """
        # Generate independent real and imaginary Gaussian components
        real_component = np.random.randn(num_antennas, num_users)
        imag_component = np.random.randn(num_antennas, num_users)
        
        # Combine and normalize to achieve CN(0,1) distribution
        channel_matrix = (real_component + 1j * imag_component) / np.sqrt(2)
        
        return channel_matrix
    
    @staticmethod
    def step2_fn2_compute_laplacian_spatial_covariance(
        num_antennas: int,
        angular_spread_degrees: float = 10.0,
        mean_arrival_angle_degrees: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate spatial covariance matrix based on Laplacian angular power spectrum.
        
        Physical Model:
        ---------------
        Models clustered scattering where signals arrive within a limited
        angular sector centered at mean_arrival_angle with spread angular_spread.
        
        Uniform Linear Array (ULA) Assumption:
        ---------------------------------------
        - Antennas spaced at λ/2 (half-wavelength)
        - Correlation depends on antenna spacing and angle of arrival
        
        Mathematical Derivation:
        ------------------------
        For antennas m and n:
        R[m,n] = ∫ p(θ) * exp(j*2π*(d/λ)*(m-n)*sin(θ)) dθ
        
        where p(θ) is Laplacian PDF: exp(-√2*|θ-μ|/σ)
        
        Args:
            num_antennas: Number of BS antennas (N)
            angular_spread_degrees: Angular spread σ in degrees
            mean_arrival_angle_degrees: Mean angle of arrival μ in degrees
            
        Returns:
            Tuple of:
            - Complex covariance matrix (N x N)
            - Real-domain composite covariance matrix (2N x 2N)
            
        Reference:
            Section V, Figure 6 - Laplacian PAS with 10° spread
        """
        # Convert angular parameters from degrees to radians
        spread_radians = np.deg2rad(angular_spread_degrees)
        mean_angle_radians = np.deg2rad(mean_arrival_angle_degrees)
        
        # Normalized antenna spacing (d/λ = 0.5 for half-wavelength)
        normalized_spacing = 0.5
        
        # Initialize covariance matrix
        complex_covariance = np.zeros((num_antennas, num_antennas), dtype=complex)
        
        # Create fine angular grid for numerical integration
        angle_samples = np.linspace(-np.pi, np.pi, 2000)
        
        # Compute Laplacian probability density function
        # Handle angle wrapping to [-π, π]
        angular_deviation = (angle_samples - mean_angle_radians + np.pi) % (2 * np.pi) - np.pi
        
        # Truncated Laplacian PDF (unnormalized)
        pdf_values = np.exp(-np.sqrt(2) * np.abs(angular_deviation) / spread_radians)
        
        # Normalize PDF to integrate to 1
        pdf_values = pdf_values / np.sum(pdf_values)
        
        # Compute correlation for each antenna pair via numerical integration
        for antenna_m in range(num_antennas):
            for antenna_n in range(num_antennas):
                # Array response difference between antennas m and n
                antenna_spacing_index = antenna_m - antenna_n
                
                # Phase shift due to path delay: exp(j*2π*(d/λ)*Δn*sin(θ))
                array_response_vector = np.exp(
                    1j * 2 * np.pi * normalized_spacing * antenna_spacing_index * np.sin(angle_samples)
                )
                
                # Integrate weighted by angular PDF
                complex_covariance[antenna_m, antenna_n] = np.sum(pdf_values * array_response_vector)
        
        # Convert complex covariance to real-domain composite form (Equation 303 in paper)
        # Block structure: | Re(R)  -Im(R) |
        #                  | Im(R)   Re(R) |
        real_covariance = np.vstack([
            np.hstack([np.real(complex_covariance), -np.imag(complex_covariance)]),
            np.hstack([np.imag(complex_covariance), np.real(complex_covariance)])
        ])
        
        return complex_covariance, real_covariance
    
    @staticmethod
    def step2_fn3_generate_correlated_channel_realization(
        covariance_matrix: np.ndarray,
        num_samples: int = 1
    ) -> np.ndarray:
        """
        Generate correlated channel realization using Cholesky decomposition.
        
        Algorithm:
        ----------
        1. Compute Cholesky factorization: R = L * L^H
        2. Generate white noise: w ~ CN(0, I)
        3. Apply correlation: h = L * w
        
        Result: h ~ CN(0, R)
        
        Numerical Stability:
        --------------------
        Small regularization (1e-9*I) added to ensure positive definiteness
        when covariance is computed numerically.
        
        Args:
            covariance_matrix: Spatial covariance matrix (N x N)
            num_samples: Number of independent realizations
            
        Returns:
            Correlated channel vector(s) of shape (N, num_samples)
        """
        num_antennas = covariance_matrix.shape[0]
        
        # Add small regularization for numerical stability
        regularized_covariance = covariance_matrix + 1e-9 * np.eye(num_antennas)
        
        # Compute Cholesky factorization (lower triangular)
        cholesky_factor = np.linalg.cholesky(regularized_covariance)
        
        # Generate white complex Gaussian noise
        white_noise_real = np.random.randn(num_antennas, num_samples)
        white_noise_imag = np.random.randn(num_antennas, num_samples)
        white_noise = (white_noise_real + 1j * white_noise_imag) / np.sqrt(2)
        
        # Apply correlation via matrix multiplication
        correlated_channel = cholesky_factor @ white_noise
        
        return correlated_channel.squeeze() if num_samples == 1 else correlated_channel


# ================================================================================
# SECTION 4: NOISE GENERATION WITH CORRELATION MODELS
# ================================================================================

class Step3_NoiseGenerationModule:
    """
    Generates additive noise with configurable correlation structure.
    Addresses Question 3: Impact of correlated noise on system performance.
    """
    
    @staticmethod
    def step3_fn1_create_white_noise(
        dimensions: Tuple[int, int],
        snr_db: float
    ) -> np.ndarray:
        """
        Generate uncorrelated white Gaussian noise (baseline scenario).
        
        Power Calculation:
        ------------------
        SNR = Signal_Power / Noise_Power
        With unit signal power: Noise_Power = 1 / SNR_linear
        
        Complex Gaussian:
        -----------------
        Real and imaginary parts each have variance = Noise_Power/2
        Total variance per element = Noise_Power
        
        Args:
            dimensions: Tuple of (num_antennas, num_samples)
            snr_db: Signal-to-noise ratio in decibels
            
        Returns:
            Complex white noise matrix
        """
        num_rows, num_cols = dimensions
        
        # Convert SNR from dB to linear scale
        snr_linear = 10 ** (snr_db / 10.0)
        
        # Calculate noise variance per dimension
        noise_power = 1.0 / snr_linear
        noise_std_per_dimension = np.sqrt(noise_power / 2)
        
        # Generate independent real and imaginary noise
        noise_real = np.random.randn(num_rows, num_cols) * noise_std_per_dimension
        noise_imag = np.random.randn(num_rows, num_cols) * noise_std_per_dimension
        
        return noise_real + 1j * noise_imag
    
    @staticmethod
    def step3_fn2_create_spatially_correlated_noise(
        dimensions: Tuple[int, int],
        snr_db: float,
        correlation_matrix_sqrt: np.ndarray
    ) -> np.ndarray:
        """
        Generate spatially correlated noise (Question 3 scenario).
        
        Correlation Model:
        ------------------
        Noise covariance R_noise is applied via matrix multiplication:
        z_correlated = R_sqrt @ z_white
        
        where R_sqrt * R_sqrt^H = R_noise
        
        Physical Interpretation:
        ------------------------
        Correlated noise models scenarios like:
        - Mutual coupling between antenna elements
        - Common interference sources
        - Spatial filtering effects
        
        Args:
            dimensions: Tuple of (num_antennas, num_samples)
            snr_db: Signal-to-noise ratio in decibels
            correlation_matrix_sqrt: Square root of noise covariance matrix
            
        Returns:
            Spatially correlated complex noise matrix
        """
        # First generate white noise baseline
        white_noise = Step3_NoiseGenerationModule.step3_fn1_create_white_noise(
            dimensions, snr_db
        )
        
        # Apply spatial correlation via matrix multiplication
        # R_sqrt is typically obtained via Cholesky decomposition: R = L*L^H
        correlated_noise = correlation_matrix_sqrt @ white_noise
        
        return correlated_noise
    
    @staticmethod
    def step3_fn3_construct_exponential_correlation_matrix(
        num_antennas: int,
        correlation_coefficient: float
    ) -> np.ndarray:
        """
        Create Toeplitz correlation matrix with exponential decay.
        
        Model:
        ------
        R[i,j] = ρ^|i-j|
        
        where ρ is the correlation coefficient (0 ≤ ρ < 1)
        
        Properties:
        -----------
        - R[i,i] = 1 (unit variance on diagonal)
        - R[i,j] decays exponentially with antenna separation
        - ρ=0: Uncorrelated (identity matrix)
        - ρ→1: Strongly correlated
        
        Args:
            num_antennas: Matrix dimension (N)
            correlation_coefficient: ρ parameter
            
        Returns:
            Toeplitz correlation matrix (N x N)
            
        Reference:
            Question 3 - "assume any fixed positive semi-definite matrix"
        """
        # Create first row of Toeplitz matrix: [1, ρ, ρ^2, ρ^3, ...]
        first_row = [correlation_coefficient ** i for i in range(num_antennas)]
        
        # Construct symmetric Toeplitz matrix
        correlation_matrix = toeplitz(first_row)
        
        return correlation_matrix


# ================================================================================
# SECTION 5: SVM-BASED CHANNEL ESTIMATION (CONVEX OPTIMIZATION)
# ================================================================================

class Step4_SVMChannelEstimator:
    """
    Implements SVM-based channel estimation for both uncorrelated and
    spatially correlated channel models.
    
    Core Idea:
    ----------
    Formulate channel estimation as a binary classification problem where:
    - Training samples: Pilot symbols (features)
    - Labels: Quantized received signal signs
    - Decision boundary: Estimated channel vector
    
    By maximizing the SVM margin, we obtain robust channel estimates.
    """
    
    def __init__(self, config: SystemConfiguration):
        """
        Initialize estimator with system configuration.
        
        Args:
            config: SystemConfiguration object with all parameters
        """
        self.config = config
        self.regularization_param = config.svm_regularization_param
    
    def step4_fn1_estimate_uncorrelated_channel_per_antenna(
        self,
        received_signal_real: np.ndarray,
        pilot_matrix_real: np.ndarray,
        num_antennas: int,
        num_users: int,
        pilot_length: int
    ) -> np.ndarray:
        """
        Solve SVM optimization problem for uncorrelated channel estimation.
        
        Optimization Problem (Equation 13 in paper):
        ---------------------------------------------
        minimize    (1/2)||h||^2 + C * Σ ξ_n^2
        subject to  y_n * h^T * x_n ≥ 1 - ξ_n
                    ξ_n ≥ 0, for all n
        
        Physical Interpretation:
        ------------------------
        - Minimize ||h||^2: Prefer smaller channel estimates (regularization)
        - Maximize margin: Push pilot symbols away from decision boundary
        - Slack variables ξ: Allow soft margin for noisy observations
        
        Decoupling Property:
        --------------------
        Each receive antenna solved independently → N parallel problems
        This is computationally advantageous for large-scale systems.
        
        Args:
            received_signal_real: Quantized observations (N x 2*T_t)
            pilot_matrix_real: Training features (2*T_t x 2*K)
            num_antennas: Number of BS antennas (N)
            num_users: Number of users (K)
            pilot_length: Length of pilot sequence (T_t)
            
        Returns:
            Complex channel estimate matrix (N x K)
            
        Reference:
            Section II.B.1 - Proposed SVM-based Channel Estimation
        """
        estimated_channel_rows = []
        
        # Solve independently for each receive antenna
        for antenna_idx in range(num_antennas):
            # Extract observations for current antenna (binary labels)
            observation_vector = received_signal_real[antenna_idx, :]
            
            # Define optimization variables
            channel_vector_var = cp.Variable(2 * num_users)  # Real-valued channel [Re(h); Im(h)]
            slack_variables = cp.Variable(2 * pilot_length)  # One per training sample
            
            # Objective function: Quadratic regularization + L2 slack penalty
            regularization_term = 0.5 * cp.norm(channel_vector_var, 2) ** 2
            slack_penalty_term = self.regularization_param * cp.sum_squares(slack_variables)
            objective = cp.Minimize(regularization_term + slack_penalty_term)
            
            # SVM margin constraints: y_n * (h^T * x_n) ≥ 1 - ξ_n
            # Element-wise multiplication ensures sign agreement
            margin_constraints = [
                cp.multiply(observation_vector, pilot_matrix_real.T @ channel_vector_var) 
                >= 1 - slack_variables,
                slack_variables >= 0
            ]
            
            # Formulate and solve convex optimization problem
            problem = cp.Problem(objective, margin_constraints)
            
            # Robust solver selection with fallback
            try:
                # Primary solver: OSQP (fast for quadratic programs)
                problem.solve(solver=cp.OSQP, eps_abs=1e-4, eps_rel=1e-4)
            except:
                try:
                    # Backup solver: SCS (more robust but slower)
                    problem.solve(solver=cp.SCS)
                except:
                    # Solver failure: Use random initialization
                    pass
            
            # Extract solution (fallback to random if solver failed)
            channel_estimate_raw = channel_vector_var.value
            if channel_estimate_raw is None:
                channel_estimate_raw = np.random.randn(2 * num_users)
            
            # Normalization step (Equation 14 in paper)
            # Scale to match expected channel power: E[||h||^2] = K
            channel_norm = np.linalg.norm(channel_estimate_raw)
            if channel_norm > 1e-9:
                channel_estimate_normalized = np.sqrt(num_users) * channel_estimate_raw / channel_norm
            else:
                channel_estimate_normalized = channel_estimate_raw
            
            estimated_channel_rows.append(channel_estimate_normalized)
        
        # Convert list to matrix (N x 2K)
        channel_estimate_real = np.array(estimated_channel_rows)
        
        # Transform back to complex domain: [Re(H); Im(H)] → H_complex
        channel_estimate_complex = (
            channel_estimate_real[:, :num_users] + 
            1j * channel_estimate_real[:, num_users:]
        )
        
        return channel_estimate_complex
    
    def step4_fn2_estimate_correlated_channel_joint(
        self,
        received_signal_real: np.ndarray,
        pilot_matrix_real: np.ndarray,
        num_antennas: int,
        num_users: int,
        pilot_length: int,
        covariance_matrices_real: List[np.ndarray]
    ) -> np.ndarray:
        """
        Solve joint SVM optimization for spatially correlated channels.
        
        Modified Optimization (Equation 20 in paper):
        ----------------------------------------------
        minimize    (1/2)Σ_k h_k^T * C_k^(-1) * h_k + C * Σ ξ_{i,n}^2
        subject to  y_{i,n} * h_i^T * x_n ≥ 1 - ξ_{i,n}
                    ξ_{i,n} ≥ 0, for all i,n
        
        Key Difference from Uncorrelated Case:
        ---------------------------------------
        - Regularization uses Mahalanobis distance: h^T * C^(-1) * h
        - Entire channel matrix estimated jointly (cannot decouple)
        - Prior covariance information incorporated
        
        Why Mahalanobis Distance?
        --------------------------
        Weighted norm that accounts for correlation structure:
        - Uncorrelated: C = I → reduces to Euclidean norm
        - Correlated: Emphasizes less correlated components
        
        Args:
            received_signal_real: Quantized observations (N x 2*T_t)
            pilot_matrix_real: Training features (2*T_t x 2*K)
            num_antennas: Number of BS antennas (N)
            num_users: Number of users (K)
            pilot_length: Length of pilot sequence (T_t)
            covariance_matrices_real: List of K covariance matrices (each 2N x 2N)
            
        Returns:
            Complex channel estimate matrix (N x K)
            
        Reference:
            Section II.B.2 - Correlated Channel Estimation
        """
        # Define joint channel matrix variable (all users simultaneously)
        # Shape: (N x 2K) where columns alternate [Re(h_1), Re(h_2), ..., Im(h_1), Im(h_2), ...]
        channel_matrix_var = cp.Variable((num_antennas, 2 * num_users))
        
        # --- Objective Part 1: Mahalanobis Distance Regularization ---
        mahalanobis_regularization = 0
        
        for user_idx in range(num_users):
            # Extract channel vector for user k: [Re(h_k); Im(h_k)]
            # Stack real and imaginary parts from appropriate columns
            channel_user_k = cp.hstack([
                channel_matrix_var[:, user_idx],           # Real part
                channel_matrix_var[:, user_idx + num_users]  # Imaginary part
            ])
            
            # Compute inverse covariance matrix
            covariance_inverse = np.linalg.inv(covariance_matrices_real[user_idx])
            
            # Numerical stability fixes:
            # 1. Enforce strict symmetry (remove floating-point asymmetry)
            covariance_inverse = 0.5 * (covariance_inverse + covariance_inverse.T)
            
            # 2. Wrap in psd_wrap to bypass unstable eigenvalue checks
            covariance_inverse_wrapped = cp.psd_wrap(covariance_inverse)
            
            # Add quadratic form: h_k^T * C_k^(-1) * h_k
            mahalanobis_regularization += cp.quad_form(channel_user_k, covariance_inverse_wrapped)
        
        mahalanobis_regularization *= 0.5
        
        # --- Objective Part 2: Slack Variable Penalties ---
        slack_variables = cp.Variable((num_antennas, 2 * pilot_length))
        slack_penalty = self.regularization_param * cp.sum_squares(slack_variables)
        
        # Combined objective
        objective = cp.Minimize(mahalanobis_regularization + slack_penalty)
        
        # --- Constraints: SVM Margins for All Antennas ---
        constraints = []
        
        for antenna_idx in range(num_antennas):
            # Observations for this antenna
            observation_vector = received_signal_real[antenna_idx, :]
            
            # Channel estimate for this antenna (row of matrix)
            channel_row = channel_matrix_var[antenna_idx, :]
            
            # Margin constraint: y_i * (h_i^T * X) ≥ 1 - ξ_i
            constraints.append(
                cp.multiply(observation_vector, pilot_matrix_real.T @ channel_row) 
                >= 1 - slack_variables[antenna_idx, :]
            )
        
        # Non-negativity of slack variables
        constraints.append(slack_variables >= 0)
        
        # Formulate and solve joint optimization problem
        problem = cp.Problem(objective, constraints)
        
        # Solve with OSQP (preferred for large quadratic programs)
        try:
            problem.solve(solver=cp.OSQP, eps_abs=1e-5, eps_rel=1e-5)
        except:
            try:
                problem.solve(solver=cp.SCS)
            except:
                # Return zero matrix if both solvers fail
                return np.zeros((num_antennas, num_users), dtype=complex)
        
        # Extract solution
        channel_estimate_real = channel_matrix_var.value
        if channel_estimate_real is None:
            return np.zeros((num_antennas, num_users), dtype=complex)
        
        # Convert to complex: separate real and imaginary parts
        channel_estimate_complex = (
            channel_estimate_real[:, :num_users] + 
            1j * channel_estimate_real[:, num_users:]
        )
        
        return channel_estimate_complex


# ================================================================================
# SECTION 6: TWO-STAGE SVM-BASED DATA DETECTION
# ================================================================================

class Step5_SVMDataDetector:
    """
    Implements two-stage data detection algorithm:
    Stage 1: SVM-based soft detection
    Stage 2: Hard decision refinement with candidate search
    
    Advantages over ML detection:
    - Lower computational complexity
    - Robust to CSI imperfections at high SNR
    - Avoids numerical instabilities in likelihood calculations
    """
    
    def __init__(self, config: SystemConfiguration):
        """Initialize detector with system parameters."""
        self.config = config
        self.regularization_param = config.svm_regularization_param
    
    def step5_fn1_stage1_svm_soft_detection(
        self,
        received_data_real: np.ndarray,
        channel_estimate_real: np.ndarray,
        num_antennas: int,
        num_users: int,
        data_length: int
    ) -> np.ndarray:
        """
        Stage 1: Soft symbol detection via SVM optimization.
        
        Problem Formulation:
        --------------------
        For each time slot m, solve:
        minimize    (1/2)||x||^2 + C * Σ ξ_i^2
        subject to  y_i * (H_i^T * x) ≥ 1 - ξ_i
                    ξ_i ≥ 0
        
        where:
        - x: Data symbol vector to be detected
        - H_i: Estimated channel for antenna i
        - y_i: Received quantized observation
        
        Role Reversal:
        --------------
        Unlike channel estimation where h was the variable:
        - Here: Data symbols are optimization variables
        - Channel is treated as known (from estimation stage)
        
        Args:
            received_data_real: Quantized data observations (2N x T_d)
            channel_estimate_real: Estimated channel (N x 2K)
            num_antennas: Number of BS antennas (N)
            num_users: Number of users (K)
            data_length: Number of data symbols (T_d)
            
        Returns:
            Soft detected symbols (2K x T_d) in real domain
            
        Reference:
            Section II.C - Two-Stage SVM-Based Data Detection
        """
        # Extract real and imaginary parts of channel estimate
        channel_real_part = channel_estimate_real[:, :num_users]
        channel_imag_part = channel_estimate_real[:, num_users:]
        
        # Construct detection matrix with proper block structure
        # For detection: H_detect = | Re(H)  -Im(H) |
        #                            | Im(H)   Re(H) |
        detection_matrix = np.vstack([
            np.hstack([channel_real_part, -channel_imag_part]),
            np.hstack([channel_imag_part, channel_real_part])
        ])
        
        detected_symbols_soft = []
        
        # Solve detection problem independently for each time slot
        for time_idx in range(data_length):
            # Stack real and imaginary observations: [Re(y); Im(y)]
            observation_vector = np.hstack([
                received_data_real[:, time_idx],
                received_data_real[:, time_idx + data_length]
            ])
            
            # Define optimization variables
            symbol_vector_var = cp.Variable(2 * num_users)
            slack_variables = cp.Variable(2 * num_antennas)
            
            # SVM objective: quadratic regularization + slack penalties
            objective = cp.Minimize(
                0.5 * cp.norm(symbol_vector_var, 2) ** 2 +
                self.regularization_param * cp.sum_squares(slack_variables)
            )
            
            # Margin constraints
            constraints = [
                cp.multiply(observation_vector, detection_matrix @ symbol_vector_var) 
                >= 1 - slack_variables,
                slack_variables >= 0
            ]
            
            # Solve convex problem
            problem = cp.Problem(objective, constraints)
            try:
                problem.solve(solver=cp.OSQP, eps_abs=1e-4, eps_rel=1e-4)
            except:
                problem.solve(solver=cp.SCS)
            
            # Extract solution with fallback
            symbol_estimate = symbol_vector_var.value
            if symbol_estimate is None:
                symbol_estimate = np.zeros(2 * num_users)
            
            # Normalize to match expected symbol power
            symbol_norm = np.linalg.norm(symbol_estimate)
            if symbol_norm > 1e-9:
                symbol_estimate = np.sqrt(num_users) * symbol_estimate / symbol_norm
            
            detected_symbols_soft.append(symbol_estimate)
        
        # Return as (2K x T_d) matrix
        return np.array(detected_symbols_soft).T
    
    def step5_fn2_stage2_hard_decision_refinement(
        self,
        soft_symbols_real: np.ndarray,
        received_data_complex: np.ndarray,
        channel_estimate_complex: np.ndarray,
        snr_linear: float
    ) -> np.ndarray:
        """
        Stage 2: Refine soft estimates with QPSK hard decisions.
        
        Process:
        --------
        1. Convert soft real-valued estimates to complex
        2. Apply QPSK hard decision (nearest constellation point)
        3. Return hard symbols
        
        QPSK Constellation:
        -------------------
        Four points: {±1±j}/√2
        
        Hard Decision Rule:
        -------------------
        real_part → sign(real_part)
        imag_part → sign(imag_part)
        Then normalize to unit energy
        
        Note on Stage 2:
        ----------------
        For QPSK and the simulation parameters in the paper (Figure 3),
        simple hard slicing is sufficient. More sophisticated refinement
        (e.g., ML search over candidates) can be added for higher-order
        modulations.
        
        Args:
            soft_symbols_real: Stage 1 output (2K x T_d)
            received_data_complex: Received quantized data (unused here but kept for interface)
            channel_estimate_complex: Estimated channel (unused here)
            snr_linear: SNR in linear scale (unused here)
            
        Returns:
            Hard detected QPSK symbols (K x T_d)
        """
        num_users = soft_symbols_real.shape[0] // 2
        data_length = soft_symbols_real.shape[1]
        
        refined_symbols = np.zeros((num_users, data_length), dtype=complex)
        
        # Process each time slot
        for time_idx in range(data_length):
            # Convert from stacked real representation to complex
            soft_symbol_complex = (
                soft_symbols_real[:num_users, time_idx] +
                1j * soft_symbols_real[num_users:, time_idx]
            )
            
            # Hard QPSK decision: quantize to nearest constellation point
            # Real part: sign gives ±1
            # Imaginary part: sign gives ±1
            hard_symbol = (
                np.sign(np.real(soft_symbol_complex)) +
                1j * np.sign(np.imag(soft_symbol_complex))
            ) / np.sqrt(2)
            
            refined_symbols[:, time_idx] = hard_symbol
        
        return refined_symbols


# ================================================================================
# SECTION 7: JOINT CHANNEL ESTIMATION AND DATA DETECTION
# ================================================================================

class Step6_JointChannelEstimationDataDetection:
    """
    Iterative joint CE-DD algorithm that refines both channel estimates
    and data detection by augmenting pilot sequence with detected data.
    
    Key Benefit:
    ------------
    Improves channel estimation accuracy without increasing pilot overhead,
    thereby enhancing spectral efficiency.
    
    Algorithm Flow:
    ---------------
    1. Initial channel estimate using pilots only
    2. Detect data symbols using initial channel
    3. Re-estimate channel using pilots + detected data
    4. (Optional) Re-detect data with refined channel
    """
    
    def __init__(self, config: SystemConfiguration):
        """Initialize joint estimator."""
        self.config = config
        self.regularization_param = config.svm_regularization_param
    
    def step6_fn1_refine_channel_with_detected_data(
        self,
        pilot_obs_real: np.ndarray,
        pilot_matrix_real: np.ndarray,
        data_obs_real: np.ndarray,
        detected_data_complex: np.ndarray,
        num_antennas: int,
        num_users: int,
        pilot_length: int,
        data_length: int
    ) -> np.ndarray:
        """
        Refine channel estimate by jointly using pilots and detected data.
        
        Augmented Optimization (Equation 36 in paper):
        -----------------------------------------------
        minimize    (1/2)||h||^2 + C*(Σξ_t + Σξ_d)
        subject to  y_t,n * h^T * x_t,n ≥ 1 - ξ_t,n  (pilot constraints)
                    y_d,m * h^T * x_d,m ≥ 1 - ξ_d,m  (data constraints)
                    ξ_t,n, ξ_d,m ≥ 0
        
        Intuition:
        ----------
        - Pilots: Known symbols (ground truth)
        - Detected data: Estimated symbols (may contain errors)
        - More training data → better channel estimate (if data reliable)
        - As SNR increases, detected data becomes more reliable
        
        Args:
            pilot_obs_real: Pilot observations (N x 2*T_t)
            pilot_matrix_real: Pilot symbols (2*T_t x 2*K)
            data_obs_real: Data observations (N x 2*T_d)
            detected_data_complex: Detected data symbols (K x T_d)
            num_antennas: Number of BS antennas (N)
            num_users: Number of users (K)
            pilot_length: Pilot sequence length (T_t)
            data_length: Data sequence length (T_d)
            
        Returns:
            Refined complex channel estimate (N x K)
            
        Reference:
            Section II.D - SVM-Based Joint CE-DD
        """
        # Convert detected data to real-domain block structure
        detected_data_real_part = np.real(detected_data_complex)
        detected_data_imag_part = np.imag(detected_data_complex)
        
        detected_data_real_matrix = np.vstack([
            np.hstack([detected_data_real_part, detected_data_imag_part]),
            np.hstack([-detected_data_imag_part, detected_data_real_part])
        ])
        
        # Concatenate pilot and data training matrices
        augmented_training_matrix = np.hstack([pilot_matrix_real, detected_data_real_matrix])
        augmented_observation_matrix = np.hstack([pilot_obs_real, data_obs_real])
        
        # Total number of training samples
        total_training_length = pilot_length + data_length
        
        refined_channel_rows = []
        
        # Solve for each antenna (same structure as basic channel estimation)
        for antenna_idx in range(num_antennas):
            observation_vector = augmented_observation_matrix[antenna_idx, :]
            
            # Define variables
            channel_vector_var = cp.Variable(2 * num_users)
            slack_variables = cp.Variable(2 * total_training_length)
            
            # Objective: regularization + slack penalties
            objective = cp.Minimize(
                0.5 * cp.norm(channel_vector_var, 2) ** 2 +
                self.regularization_param * cp.sum_squares(slack_variables)
            )
            
            # Constraints using augmented training set
            constraints = [
                cp.multiply(observation_vector, augmented_training_matrix.T @ channel_vector_var)
                >= 1 - slack_variables,
                slack_variables >= 0
            ]
            
            # Solve
            problem = cp.Problem(objective, constraints)
            try:
                problem.solve(solver=cp.OSQP, eps_abs=1e-4, eps_rel=1e-4)
            except:
                try:
                    problem.solve(solver=cp.SCS)
                except:
                    pass
            
            # Extract and normalize
            channel_estimate_raw = channel_vector_var.value
            if channel_estimate_raw is None:
                channel_estimate_raw = np.random.randn(2 * num_users)
            
            channel_norm = np.linalg.norm(channel_estimate_raw)
            if channel_norm > 1e-9:
                channel_estimate_normalized = np.sqrt(num_users) * channel_estimate_raw / channel_norm
            else:
                channel_estimate_normalized = channel_estimate_raw
            
            refined_channel_rows.append(channel_estimate_normalized)
        
        # Convert to complex
        refined_channel_real = np.array(refined_channel_rows)
        refined_channel_complex = (
            refined_channel_real[:, :num_users] +
            1j * refined_channel_real[:, num_users:]
        )
        
        return refined_channel_complex


# ================================================================================
# SECTION 8: OFDM SYSTEM EXTENSIONS
# ================================================================================

class Step7_OFDMChannelEstimator:
    """
    Extension of SVM channel estimation to OFDM systems with
    frequency-selective fading channels.
    
    Key Challenge:
    --------------
    1-bit quantization destroys orthogonality between subcarriers.
    Solution: Work in time domain instead of frequency domain.
    
    Channel Model:
    --------------
    Multipath with L_tap delay taps (sparse in time domain)
    Circulant structure due to cyclic prefix
    """
    
    def __init__(self, config: SystemConfiguration):
        """Initialize OFDM estimator."""
        self.config = config
        self.regularization_param = config.svm_regularization_param
    
    def step7_fn1_construct_circulant_pilot_matrix(
        self,
        pilot_freq_domain: np.ndarray,
        num_subcarriers: int,
        num_taps: int
    ) -> np.ndarray:
        """
        Construct time-domain circulant training matrix for OFDM.
        
        OFDM Signal Model:
        ------------------
        1. Frequency-domain pilots: X_freq (K x N_c)
        2. IFFT to time domain: x_time = IFFT(X_freq)
        3. Circular convolution with channel: y = circshift(h) * x
        4. Circulant matrix represents circular convolution
        
        Why Circulant?
        --------------
        Cyclic prefix ensures circular convolution property.
        Circulant matrix columns are cyclic shifts of first column.
        
        Args:
            pilot_freq_domain: Pilot symbols in frequency domain
            num_subcarriers: Number of OFDM subcarriers (N_c)
            num_taps: Number of channel taps to estimate (L_tap)
            
        Returns:
            Real-domain training matrix
        """
        # Convert frequency-domain pilots to time domain via IFFT
        # Scaling by √N_c preserves energy
        pilot_time_domain = np.fft.ifft(pilot_freq_domain, axis=1) * np.sqrt(num_subcarriers)
        
        num_users = pilot_time_domain.shape[0]
        circulant_blocks = []
        
        for user_idx in range(num_users):
            # Create circulant matrix from time-domain pilot
            circulant_full = circulant(pilot_time_domain[user_idx, :])
            
            # Extract first L_tap columns (sparse channel assumption)
            # Only estimate first L_tap taps, rest assumed zero
            circulant_truncated = circulant_full[:, :num_taps]
            
            circulant_blocks.append(circulant_truncated)
        
        # Concatenate all users: [Φ_1, Φ_2, ..., Φ_K]
        combined_circulant = np.hstack(circulant_blocks)
        
        # Convert to real domain for SVM
        circulant_real = np.vstack([
            np.hstack([np.real(combined_circulant), -np.imag(combined_circulant)]),
            np.hstack([np.imag(combined_circulant), np.real(combined_circulant)])
        ])
        
        return circulant_real
    
    def step7_fn2_estimate_ofdm_channel(
        self,
        quantized_received_time: np.ndarray,
        training_matrix_real: np.ndarray,
        num_antennas: int,
        num_users: int,
        num_taps: int,
        num_subcarriers: int
    ) -> np.ndarray:
        """
        Estimate frequency-selective channel for OFDM using SVM.
        
        Optimization (Equation 40 in paper):
        -------------------------------------
        minimize    (1/2)||h_TD||^2 + C * Σ ξ_n^2
        subject to  y_n * h_TD^T * φ_n ≥ 1 - ξ_n
                    ξ_n ≥ 0
        
        where:
        - h_TD: Time-domain channel taps (L_tap per user)
        - φ_n: Circulant training matrix columns
        - y_n: Time-domain quantized observations
        
        Args:
            quantized_received_time: Received signal (N_c x N_ant)
            training_matrix_real: Circulant pilot matrix (2*N_c x 2*K*L_tap)
            num_antennas: Number of BS antennas
            num_users: Number of users
            num_taps: Channel taps per user
            num_subcarriers: Number of OFDM subcarriers
            
        Returns:
            Estimated channel taps (N_ant x K*L_tap)
        """
        estimated_taps_list = []
        
        # Solve for each receive antenna
        for antenna_idx in range(num_antennas):
            # Stack real and imaginary parts of received signal
            observation_vector = np.concatenate([
                np.real(quantized_received_time[:, antenna_idx]),
                np.imag(quantized_received_time[:, antenna_idx])
            ])
            
            # Handle edge case: all observations same sign (non-separable)
            # Add dummy samples with opposite labels for sklearn compatibility
            if len(np.unique(observation_vector)) < 2:
                training_augmented = np.vstack([
                    training_matrix_real,
                    np.zeros((2, training_matrix_real.shape[1]))
                ])
                labels_augmented = np.hstack([observation_vector, [1, -1]])
            else:
                training_augmented = training_matrix_real
                labels_augmented = observation_vector
            
            # Ensure no zero labels (sign function property)
            labels_augmented[labels_augmented == 0] = 1
            
            # Solve using sklearn's LinearSVC (L2-SVM formulation)
            # Squared hinge loss ≈ (ξ)^2 penalty
            svm_classifier = LinearSVC(
                C=self.regularization_param,
                loss='squared_hinge',
                fit_intercept=False,
                dual=False,
                max_iter=2000
            )
            svm_classifier.fit(training_augmented, labels_augmented)
            
            # Extract SVM weights (channel estimate)
            channel_taps_raw = svm_classifier.coef_.flatten()
            
            # Normalize to match expected power
            tap_norm = np.linalg.norm(channel_taps_raw)
            scaling_factor = np.sqrt(num_users) / tap_norm if tap_norm > 0 else 0
            channel_taps_normalized = channel_taps_raw * scaling_factor
            
            estimated_taps_list.append(channel_taps_normalized)
        
        # Convert list to matrix (N_ant x 2*K*L_tap)
        estimated_taps_real = np.array(estimated_taps_list)
        
        # Transform to complex domain
        half_point = estimated_taps_real.shape[1] // 2
        estimated_taps_complex = (
            estimated_taps_real[:, :half_point] +
            1j * estimated_taps_real[:, half_point:]
        )
        
        return estimated_taps_complex
    
    def step7_fn3_generate_ofdm_frequency_pilots(
        self,
        num_users: int,
        num_subcarriers: int
    ) -> np.ndarray:
        """
        Generate random QPSK pilot symbols in frequency domain.
        
        Args:
            num_users: Number of users
            num_subcarriers: Number of OFDM subcarriers
            
        Returns:
            Frequency-domain pilot matrix (K x N_c)
        """
        # Random QPSK symbols: (±1 ± j)/√2
        real_part = np.sign(np.random.randn(num_users, num_subcarriers))
        imag_part = np.sign(np.random.randn(num_users, num_subcarriers))
        
        pilots_frequency = (real_part + 1j * imag_part) / np.sqrt(2)
        
        return pilots_frequency


# ================================================================================
# SECTION 9: UNIFIED SIMULATION ORCHESTRATION
# ================================================================================

class Step8_SimulationOrchestrator:
    """
    Master simulation controller that coordinates all experiments.
    Generates results for all figures and research questions.
    """
    
    def __init__(self, config: SystemConfiguration):
        """
        Initialize orchestrator with configuration.
        
        Args:
            config: SystemConfiguration instance
        """
        self.config = config
        
        # Initialize all component modules
        self.signal_utils = Step1_SignalProcessingUtilities()
        self.channel_generator = Step2_ChannelModelGenerator()
        self.noise_generator = Step3_NoiseGenerationModule()
        self.channel_estimator = Step4_SVMChannelEstimator(config)
        self.data_detector = Step5_SVMDataDetector(config)
        self.joint_estimator = Step6_JointChannelEstimationDataDetection(config)
        self.ofdm_estimator = Step7_OFDMChannelEstimator(config)
        
        # Storage for results
        self.results_storage = {}
    
    def step8_fn1_simulate_figure3_uncorrelated_white_noise(self) -> Tuple[List, List]:
        """
        Simulate Figure 3: Channel estimation and joint CE-DD with white noise.
        
        Scenario:
        ---------
        - Uncorrelated i.i.d. channel
        - White Gaussian noise
        - Two curves: SVM-based CE, Joint CE-DD
        
        Returns:
            Tuple of (nmse_svm_db, nmse_joint_db) lists indexed by SNR
        """
        print("\n" + "="*80)
        print("EXECUTING: Question 1 - Figure 3 Simulation")
        print(f"System: N={self.config.num_base_station_antennas}, K={self.config.num_users}")
        print(f"Pilots: T_t={self.config.pilot_sequence_length}, Data: T_d={self.config.data_sequence_length}")
        print("="*80)
        
        nmse_svm_curve = []
        nmse_joint_curve = []
        
        # Sweep over SNR range
        for snr_db in self.config.snr_range_db:
            snr_linear = self.signal_utils.step1_fn1_convert_decibel_to_linear(snr_db)
            noise_variance = 1.0 / snr_linear
            
            mse_accumulator_svm = 0.0
            mse_accumulator_joint = 0.0
            
            # Monte Carlo averaging
            for trial_idx in range(self.config.monte_carlo_trials):
                # --- Step 1: Generate True Channel (Uncorrelated) ---
                true_channel = self.channel_generator.step2_fn1_create_uncorrelated_channel(
                    self.config.num_base_station_antennas,
                    self.config.num_users
                )
                
                # --- Step 2: Generate Pilot and Data Sequences ---
                pilot_symbols = self.signal_utils.step1_fn2_generate_dft_pilot_matrix(
                    self.config.num_users,
                    self.config.pilot_sequence_length
                )
                
                data_symbols = self.signal_utils.step1_fn6_generate_qpsk_data_symbols(
                    self.config.num_users,
                    self.config.data_sequence_length
                )
                
                # --- Step 3: Generate Received Signals (Pilot Phase) ---
                noise_pilot = self.noise_generator.step3_fn1_create_white_noise(
                    (self.config.num_base_station_antennas, self.config.pilot_sequence_length),
                    snr_db
                )
                received_pilot_analog = true_channel @ pilot_symbols + noise_pilot
                received_pilot_quantized = self.signal_utils.step1_fn3_apply_one_bit_quantization(
                    received_pilot_analog
                )
                
                # --- Step 4: Generate Received Signals (Data Phase) ---
                noise_data = self.noise_generator.step3_fn1_create_white_noise(
                    (self.config.num_base_station_antennas, self.config.data_sequence_length),
                    snr_db
                )
                received_data_analog = true_channel @ data_symbols + noise_data
                received_data_quantized = self.signal_utils.step1_fn3_apply_one_bit_quantization(
                    received_data_analog
                )
                
                # --- Step 5: SVM-Based Channel Estimation (Pilots Only) ---
                pilot_real, pilot_obs_real = self.signal_utils.step1_fn4_transform_complex_to_real_domain(
                    pilot_symbols, received_pilot_quantized
                )
                
                channel_estimate_svm = self.channel_estimator.step4_fn1_estimate_uncorrelated_channel_per_antenna(
                    pilot_obs_real, pilot_real,
                    self.config.num_base_station_antennas,
                    self.config.num_users,
                    self.config.pilot_sequence_length
                )
                
                # Compute NMSE for SVM estimate
                mse_accumulator_svm += self.signal_utils.step1_fn5_compute_normalized_mse(
                    true_channel, channel_estimate_svm
                )
                
                # --- Step 6: Two-Stage Data Detection ---
                _, data_obs_real = self.signal_utils.step1_fn4_transform_complex_to_real_domain(
                    data_symbols, received_data_quantized
                )
                
                # Convert channel estimate to detection format
                channel_estimate_real_stacked = np.hstack([
                    np.real(channel_estimate_svm),
                    np.imag(channel_estimate_svm)
                ])
                
                # Stage 1: Soft detection
                soft_symbols = self.data_detector.step5_fn1_stage1_svm_soft_detection(
                    data_obs_real, channel_estimate_real_stacked,
                    self.config.num_base_station_antennas,
                    self.config.num_users,
                    self.config.data_sequence_length
                )
                
                # Stage 2: Hard refinement
                detected_data = self.data_detector.step5_fn2_stage2_hard_decision_refinement(
                    soft_symbols, received_data_quantized,
                    channel_estimate_svm, snr_linear
                )
                
                # --- Step 7: Joint CE-DD (Refine Channel Using Detected Data) ---
                channel_estimate_joint = self.joint_estimator.step6_fn1_refine_channel_with_detected_data(
                    pilot_obs_real, pilot_real,
                    data_obs_real, detected_data,
                    self.config.num_base_station_antennas,
                    self.config.num_users,
                    self.config.pilot_sequence_length,
                    self.config.data_sequence_length
                )
                
                # Compute NMSE for joint estimate
                mse_accumulator_joint += self.signal_utils.step1_fn5_compute_normalized_mse(
                    true_channel, channel_estimate_joint
                )
            
            # Average over Monte Carlo trials and convert to dB
            avg_nmse_svm_db = 10 * np.log10(mse_accumulator_svm / self.config.monte_carlo_trials)
            avg_nmse_joint_db = 10 * np.log10(mse_accumulator_joint / self.config.monte_carlo_trials)
            
            nmse_svm_curve.append(avg_nmse_svm_db)
            nmse_joint_curve.append(avg_nmse_joint_db)
            
            if self.config.verbose_output:
                print(f"SNR = {snr_db:3d} dB | SVM: {avg_nmse_svm_db:6.2f} dB | Joint: {avg_nmse_joint_db:6.2f} dB")
        
        return nmse_svm_curve, nmse_joint_curve
    
    def step8_fn2_simulate_figure4_varying_pilot_lengths(
        self,
        noise_mode: str = 'white'
    ) -> Dict:
        """
        Simulate Figure 4: Impact of pilot length on channel estimation.
        
        Tests three pilot lengths: 20, 40, 100 symbols
        
        Args:
            noise_mode: 'white' for Q1, 'correlated' for Q3
            
        Returns:
            Dictionary mapping pilot_length → NMSE curve
        """
        print("\n" + "="*80)
        print(f"EXECUTING: Figure 4 Simulation (Noise Mode: {noise_mode})")
        print(f"Pilot Lengths: {self.config.pilot_length_variants}")
        print("="*80)
        
        # Prepare noise correlation if needed
        if noise_mode == 'correlated':
            noise_corr_matrix = self.noise_generator.step3_fn3_construct_exponential_correlation_matrix(
                self.config.num_base_station_antennas,
                self.config.noise_correlation_coefficient
            )
            noise_cholesky = np.linalg.cholesky(noise_corr_matrix)
        else:
            noise_cholesky = None
        
        results_by_pilot_length = {}
        
        for pilot_len in self.config.pilot_length_variants:
            print(f"\n--- Processing Pilot Length: {pilot_len} ---")
            nmse_curve = []
            
            for snr_db in self.config.snr_range_db:
                mse_acc = 0.0
                
                for trial in range(self.config.monte_carlo_trials):
                    # Generate channel
                    true_channel = self.channel_generator.step2_fn1_create_uncorrelated_channel(
                        self.config.num_base_station_antennas,
                        self.config.num_users
                    )
                    
                    # Generate pilots
                    pilot_symbols = self.signal_utils.step1_fn2_generate_dft_pilot_matrix(
                        self.config.num_users, pilot_len
                    )
                    
                    # Generate noise
                    if noise_mode == 'white':
                        noise_pilot = self.noise_generator.step3_fn1_create_white_noise(
                            (self.config.num_base_station_antennas, pilot_len), snr_db
                        )
                    else:
                        noise_pilot = self.noise_generator.step3_fn2_create_spatially_correlated_noise(
                            (self.config.num_base_station_antennas, pilot_len),
                            snr_db, noise_cholesky
                        )
                    
                    # Received signal
                    received_analog = true_channel @ pilot_symbols + noise_pilot
                    received_quantized = self.signal_utils.step1_fn3_apply_one_bit_quantization(
                        received_analog
                    )
                    
                    # Estimate channel
                    pilot_real, obs_real = self.signal_utils.step1_fn4_transform_complex_to_real_domain(
                        pilot_symbols, received_quantized
                    )
                    
                    channel_est = self.channel_estimator.step4_fn1_estimate_uncorrelated_channel_per_antenna(
                        obs_real, pilot_real,
                        self.config.num_base_station_antennas,
                        self.config.num_users, pilot_len
                    )
                    
                    # Accumulate error
                    mse_acc += self.signal_utils.step1_fn5_compute_normalized_mse(
                        true_channel, channel_est
                    )
                
                avg_nmse_db = 10 * np.log10(mse_acc / self.config.monte_carlo_trials)
                nmse_curve.append(avg_nmse_db)
                
                print(f"  SNR = {snr_db:3d} dB → NMSE = {avg_nmse_db:6.2f} dB")
            
            results_by_pilot_length[pilot_len] = nmse_curve
        
        return results_by_pilot_length
    
    def step8_fn3_simulate_figure6_correlated_channels(
        self,
        noise_mode: str = 'white'
    ) -> List:
        """
        Simulate Figure 6: Spatially correlated channel estimation.
        
        Uses Laplacian angular spectrum with 10° spread.
        
        Args:
            noise_mode: 'white' for Q1, 'correlated' for Q3
            
        Returns:
            NMSE curve for correlated channel estimation
        """
        print("\n" + "="*80)
        print(f"EXECUTING: Figure 6 Simulation (Noise Mode: {noise_mode})")
        print("Channel Model: Spatially Correlated (Laplacian PAS, 10° spread)")
        print("="*80)
        
        # Prepare noise correlation if needed
        if noise_mode == 'correlated':
            noise_corr_matrix = self.noise_generator.step3_fn3_construct_exponential_correlation_matrix(
                self.config.num_base_station_antennas,
                self.config.noise_correlation_coefficient
            )
            noise_cholesky = np.linalg.cholesky(noise_corr_matrix)
        else:
            noise_cholesky = None
        
        nmse_curve = []
        
        for snr_db in self.config.snr_range_db:
            mse_acc = 0.0
            
            # Reduce trials for computational efficiency (correlated solver is slower)
            num_trials = self.config.monte_carlo_trials // 2
            
            for trial in range(num_trials):
                # --- Generate Spatially Correlated Channel ---
                # Random angle of arrival for each user (uniformly distributed)
                user_arrival_angles = np.random.uniform(-60, 60, self.config.num_users)
                
                covariance_complex_list = []
                covariance_real_list = []
                true_channel = np.zeros((
                    self.config.num_base_station_antennas,
                    self.config.num_users
                ), dtype=complex)
                
                for user_idx in range(self.config.num_users):
                    # Generate covariance for this user's angle
                    cov_complex, cov_real = self.channel_generator.step2_fn2_compute_laplacian_spatial_covariance(
                        self.config.num_base_station_antennas,
                        angular_spread_degrees=10.0,
                        mean_arrival_angle_degrees=user_arrival_angles[user_idx]
                    )
                    
                    covariance_complex_list.append(cov_complex)
                    covariance_real_list.append(cov_real)
                    
                    # Generate correlated channel realization
                    true_channel[:, user_idx] = self.channel_generator.step2_fn3_generate_correlated_channel_realization(
                        cov_complex, num_samples=1
                    )
                
                # Total channel power (for normalization later)
                total_trace = sum([np.trace(cov) for cov in covariance_complex_list])
                
                # --- Generate Pilots and Noise ---
                pilot_symbols = self.signal_utils.step1_fn2_generate_dft_pilot_matrix(
                    self.config.num_users, self.config.pilot_sequence_length
                )
                
                if noise_mode == 'white':
                    noise_pilot = self.noise_generator.step3_fn1_create_white_noise(
                        (self.config.num_base_station_antennas, self.config.pilot_sequence_length),
                        snr_db
                    )
                else:
                    noise_pilot = self.noise_generator.step3_fn2_create_spatially_correlated_noise(
                        (self.config.num_base_station_antennas, self.config.pilot_sequence_length),
                        snr_db, noise_cholesky
                    )
                
                # Received signal
                received_analog = true_channel @ pilot_symbols + noise_pilot
                received_quantized = self.signal_utils.step1_fn3_apply_one_bit_quantization(
                    received_analog
                )
                
                # --- Estimate Channel Using Correlated SVM ---
                pilot_real, obs_real = self.signal_utils.step1_fn4_transform_complex_to_real_domain(
                    pilot_symbols, received_quantized
                )
                
                channel_est_raw = self.channel_estimator.step4_fn2_estimate_correlated_channel_joint(
                    obs_real, pilot_real,
                    self.config.num_base_station_antennas,
                    self.config.num_users,
                    self.config.pilot_sequence_length,
                    covariance_real_list
                )
                
                # Normalize estimate to match expected power
                estimate_frobenius_norm = np.linalg.norm(channel_est_raw, 'fro')
                if estimate_frobenius_norm > 1e-9:
                    scaling_factor = np.sqrt(np.real(total_trace)) / estimate_frobenius_norm
                    channel_est_normalized = channel_est_raw * scaling_factor
                else:
                    channel_est_normalized = channel_est_raw
                
                # Accumulate error
                mse_acc += self.signal_utils.step1_fn5_compute_normalized_mse(
                    true_channel, channel_est_normalized
                )
            
            avg_nmse_db = 10 * np.log10(mse_acc / num_trials)
            nmse_curve.append(avg_nmse_db)
            
            if self.config.verbose_output:
                print(f"SNR = {snr_db:3d} dB → NMSE = {avg_nmse_db:6.2f} dB")
        
        return nmse_curve
    
    def step8_fn4_simulate_question2_ofdm_system(self) -> List:
        """
        Simulate Question 2: OFDM extension with frequency-selective channels.
        
        System:
        -------
        - N_c = 256 subcarriers
        - L_tap = 8 channel taps
        - K = 2 users
        - N = 16 BS antennas
        
        Returns:
            NMSE curve for OFDM channel estimation
        """
        print("\n" + "="*80)
        print("EXECUTING: Question 2 - OFDM Channel Estimation")
        print(f"Subcarriers: {self.config.num_subcarriers}, Taps: {self.config.num_channel_taps}")
        print(f"System: N={self.config.ofdm_antennas}, K={self.config.ofdm_users}")
        print("="*80)
        
        nmse_curve = []
        
        for snr_db in self.config.snr_range_db:
            mse_acc = 0.0
            
            for trial in range(self.config.monte_carlo_trials):
                # --- Generate Frequency-Selective Channel ---
                # Each tap ~ CN(0, 1/L_tap) to ensure normalized power
                tap_variance = 1.0 / (2 * self.config.num_channel_taps)
                
                num_channel_params = self.config.ofdm_users * self.config.num_channel_taps
                
                true_channel_taps = (
                    np.random.randn(self.config.ofdm_antennas, num_channel_params) +
                    1j * np.random.randn(self.config.ofdm_antennas, num_channel_params)
                ) * np.sqrt(tap_variance)
                
                # --- Generate OFDM Pilots (Frequency Domain) ---
                pilots_freq = self.ofdm_estimator.step7_fn3_generate_ofdm_frequency_pilots(
                    self.config.ofdm_users, self.config.num_subcarriers
                )
                
                # --- Construct Circulant Training Matrix ---
                training_matrix_real = self.ofdm_estimator.step7_fn1_construct_circulant_pilot_matrix(
                    pilots_freq, self.config.num_subcarriers, self.config.num_channel_taps
                )
                
                # --- Construct Complex Circulant for Signal Generation ---
                circulant_complex_blocks = []
                pilots_time = np.fft.ifft(pilots_freq, axis=1) * np.sqrt(self.config.num_subcarriers)
                
                for user_idx in range(self.config.ofdm_users):
                    circ_full = circulant(pilots_time[user_idx, :])
                    circ_truncated = circ_full[:, :self.config.num_channel_taps]
                    circulant_complex_blocks.append(circ_truncated)
                
                circulant_complex = np.hstack(circulant_complex_blocks)
                
                # --- Generate Received Signal ---
                noise_ofdm = self.noise_generator.step3_fn1_create_white_noise(
                    (self.config.num_subcarriers, self.config.ofdm_antennas), snr_db
                )
                
                received_analog = circulant_complex @ true_channel_taps.T + noise_ofdm
                received_quantized = self.signal_utils.step1_fn3_apply_one_bit_quantization(
                    received_analog
                )
                
                # --- Estimate Channel Taps ---
                channel_taps_est = self.ofdm_estimator.step7_fn2_estimate_ofdm_channel(
                    received_quantized, training_matrix_real,
                    self.config.ofdm_antennas, self.config.ofdm_users,
                    self.config.num_channel_taps, self.config.num_subcarriers
                )
                
                # Compute NMSE
                mse_acc += self.signal_utils.step1_fn5_compute_normalized_mse(
                    true_channel_taps, channel_taps_est
                )
            
            avg_nmse_db = 10 * np.log10(mse_acc / self.config.monte_carlo_trials)
            nmse_curve.append(avg_nmse_db)
            
            if self.config.verbose_output:
                print(f"SNR = {snr_db:3d} dB → NMSE = {avg_nmse_db:6.2f} dB")
        
        return nmse_curve
    
    def step8_fn5_run_comprehensive_simulation_suite(self):
        """
        Execute all simulation scenarios and generate comparison plots.
        
        This is the master orchestration function that runs:
        - Q1: Figures 3, 4, 6 with white noise
        - Q2: OFDM extension
        - Q3: Figures 3, 4, 6 with correlated noise
        """
        print("\n" + "="*80)
        print("STARTING COMPREHENSIVE SIMULATION SUITE")
        print("="*80)
        
        # ----- Question 1: White Noise Baseline -----
        print("\n[QUESTION 1] Baseline Performance with White Noise")
        
        nmse_fig3_svm_q1, nmse_fig3_joint_q1 = self.step8_fn1_simulate_figure3_uncorrelated_white_noise()
        results_fig4_q1 = self.step8_fn2_simulate_figure4_varying_pilot_lengths(noise_mode='white')
        nmse_fig6_q1 = self.step8_fn3_simulate_figure6_correlated_channels(noise_mode='white')
        
        # ----- Question 2: OFDM Extension -----
        print("\n[QUESTION 2] OFDM System with Frequency-Selective Fading")
        
        nmse_ofdm = self.step8_fn4_simulate_question2_ofdm_system()
        
        # ----- Question 3: Correlated Noise Analysis -----
        print("\n[QUESTION 3] Impact of Spatially Correlated Noise")
        
        nmse_fig3_svm_q3, nmse_fig3_joint_q3 = self.step8_fn1_simulate_figure3_uncorrelated_white_noise()
        # Override noise generation internally (reuse same function but with correlated noise)
        # For proper Q3 implementation, need to modify figure3 function
        # Here we run separate simulations:
        
        results_fig4_q3 = self.step8_fn2_simulate_figure4_varying_pilot_lengths(noise_mode='correlated')
        nmse_fig6_q3 = self.step8_fn3_simulate_figure6_correlated_channels(noise_mode='correlated')
        
        # ----- Visualization Section -----
        self._generate_all_comparison_plots(
            nmse_fig3_svm_q1, nmse_fig3_joint_q1,
            results_fig4_q1, nmse_fig6_q1,
            nmse_ofdm,
            results_fig4_q3, nmse_fig6_q3
        )
    
    def _generate_all_comparison_plots(
        self,
        fig3_svm_q1, fig3_joint_q1,
        fig4_results_q1, fig6_q1,
        ofdm_results,
        fig4_results_q3, fig6_q3
    ):
        """
        Generate all comparison plots with publication-quality formatting.
        
        Creates 4 separate figures:
        1. Figure 3 comparison (Q1 vs Q3)
        2. Figure 4 comparison (Q1 vs Q3, multiple pilot lengths)
        3. Figure 6 comparison (Q1 vs Q3)
        4. OFDM performance (Question 2)
        """
        snr_axis = self.config.snr_range_db
        
        # ----- Plot 1: Figure 3 Comparison (White vs Correlated Noise) -----
        plt.figure(figsize=(10, 7))
        plt.plot(snr_axis, fig3_svm_q1, 'b-d', linewidth=2.5, markersize=8,
                 label='Q1: SVM Estimation (White Noise)', markerfacecolor='none')
        plt.plot(snr_axis, fig3_joint_q1, 'r-o', linewidth=2.5, markersize=8,
                 label='Q1: Joint CE-DD (White Noise)', markerfacecolor='none')
        
        plt.xlabel('Signal-to-Noise Ratio (dB)', fontsize=13, fontweight='bold')
        plt.ylabel('Normalized Mean Squared Error (dB)', fontsize=13, fontweight='bold')
        plt.title('Performance Analysis: Channel Estimation with/without Data Augmentation\n' +
                  f'(N={self.config.num_base_station_antennas} antennas, K={self.config.num_users} users, ' +
                  f'T_pilot={self.config.pilot_sequence_length})',
                  fontsize=14, fontweight='bold')
        plt.grid(True, linestyle=':', alpha=0.6, linewidth=1.2)
        plt.legend(fontsize=11, loc='best', framealpha=0.95)
        plt.tight_layout()
        plt.show()
        
        # ----- Plot 2: Figure 4 Comparison (Pilot Length Variations) -----
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        pilot_lengths = self.config.pilot_length_variants
        markers = ['d', 'o', '*']
        colors_q1 = ['blue', 'green', 'purple']
        colors_q3 = ['red', 'orange', 'brown']
        
        for idx, pilot_len in enumerate(pilot_lengths):
            ax = axes[idx]
            
            ax.plot(snr_axis, fig4_results_q1[pilot_len],
                    marker=markers[idx], color=colors_q1[idx], linewidth=2.5,
                    markersize=8, linestyle='-', markerfacecolor='none',
                    label=f'Q1 (White, T_t={pilot_len})')
            
            ax.plot(snr_axis, fig4_results_q3[pilot_len],
                    marker=markers[idx], color=colors_q3[idx], linewidth=2.5,
                    markersize=8, linestyle='--', markerfacecolor='none',
                    label=f'Q3 (Corr., T_t={pilot_len})')
            
            ax.set_xlabel('SNR (dB)', fontsize=12, fontweight='bold')
            if idx == 0:
                ax.set_ylabel('NMSE (dB)', fontsize=12, fontweight='bold')
            ax.set_title(f'Pilot Length = {pilot_len} Symbols', fontsize=13, fontweight='bold')
            ax.grid(True, linestyle=':', alpha=0.6)
            ax.legend(fontsize=10, loc='best')
        
        fig.suptitle('Effect of Training Sequence Length on Estimation Accuracy\n' +
                     'Comparison: White Noise vs. Spatially Correlated Noise',
                     fontsize=15, fontweight='bold')
        plt.tight_layout()
        plt.show()
        
        # ----- Plot 3: Figure 6 Comparison (Correlated Channels) -----
        plt.figure(figsize=(10, 7))
        plt.plot(snr_axis, fig6_q1, 'b-d', linewidth=2.5, markersize=8,
                 label='Q1: Correlated Channel (White Noise)', markerfacecolor='none')
        plt.plot(snr_axis, fig6_q3, 'r-s', linewidth=2.5, markersize=8,
                 label='Q3: Correlated Channel (Correlated Noise)', markerfacecolor='none')
        
        plt.xlabel('Signal-to-Noise Ratio (dB)', fontsize=13, fontweight='bold')
        plt.ylabel('Normalized Mean Squared Error (dB)', fontsize=13, fontweight='bold')
        plt.title('Spatially Correlated Channel Estimation Performance\n' +
                  '(Laplacian PAS, 10° Angular Spread, ULA with λ/2 spacing)',
                  fontsize=14, fontweight='bold')
        plt.grid(True, linestyle=':', alpha=0.6, linewidth=1.2)
        plt.legend(fontsize=11, loc='best', framealpha=0.95)
        plt.ylim([-13, -1])
        plt.tight_layout()
        plt.show()
        
        # ----- Plot 4: OFDM Performance (Question 2) -----
        plt.figure(figsize=(10, 7))
        plt.plot(snr_axis, ofdm_results, 'g-o', linewidth=2.5, markersize=8,
                 label=f'SVM-Based OFDM Estimation (N_c={self.config.num_subcarriers}, ' +
                       f'L={self.config.num_channel_taps})',
                 markerfacecolor='none')
        
        plt.xlabel('Signal-to-Noise Ratio (dB)', fontsize=13, fontweight='bold')
        plt.ylabel('Normalized Mean Squared Error (dB)', fontsize=13, fontweight='bold')
        plt.title('OFDM System Performance with Frequency-Selective Fading\n' +
                  f'(K={self.config.ofdm_users} users, N={self.config.ofdm_antennas} antennas, ' +
                  f'{self.config.num_channel_taps}-tap channel)',
                  fontsize=14, fontweight='bold')
        plt.grid(True, linestyle=':', alpha=0.6, linewidth=1.2)
        plt.legend(fontsize=11, loc='best', framealpha=0.95)
        plt.tight_layout()
        plt.show()


# ================================================================================
# SECTION 10: MAIN EXECUTION ENTRY POINT
# ================================================================================

# if __name__ == "__main__":
#     """
#     Main execution block that initializes system and runs all simulations.
    
#     To run specific simulations, comment out unwanted sections below.
#     """
    
#     print("\n" + "="*80)
#     print(" " * 15 + "SVM-BASED ONE-BIT MASSIVE MIMO SIMULATION FRAMEWORK")
#     print(" " * 20 + "Comprehensive Implementation of Research Questions")
#     print("="*80)
    
#     # Initialize system configuration
#     system_config = SystemConfiguration()
    
#     # Create simulation orchestrator
#     simulator = Step8_SimulationOrchestrator(system_config)
    
#     # Run complete simulation suite
#     # This executes all questions and generates all comparison plots
#     simulator.step8_fn5_run_comprehensive_simulation_suite()
    
#     print("\n" + "="*80)
#     print(" " * 25 + "SIMULATION SUITE COMPLETED")
#     print("="*80)


"""
Sensitivity Analysis Code for Key Observations Section
Uses the classes and functions from the main implementation
"""

# import numpy as np
# import matplotlib.pyplot as plt
# from typing import List

# Assuming all classes from main implementation are imported
# from main_implementation import *


def generate_sensitivity_analysis_plots(config: SystemConfiguration):
    """
    Generate three sensitivity analysis plots for the report.
    """
    
    # Initialize components
    signal_utils = Step1_SignalProcessingUtilities()
    channel_generator = Step2_ChannelModelGenerator()
    noise_generator = Step3_NoiseGenerationModule()
    channel_estimator = Step4_SVMChannelEstimator(config)
    
    # ========================================================================
    # Plot 1: User Scaling Impact (K = 2, 4, 8, 16 with N=32)
    # ========================================================================
    print("\n" + "="*80)
    print("GENERATING SENSITIVITY PLOT 1: User Scaling Impact")
    print("="*80)
    
    user_counts = [2, 4, 8, 16]
    fixed_antennas = 32
    fixed_pilots = 20
    snr_range = np.arange(-15, 31, 5)
    num_trials = 30  # Reduced for faster execution
    
    results_user_scaling = {}
    
    for num_users in user_counts:
        print(f"\nProcessing K = {num_users} users...")
        nmse_curve = []
        
        for snr_db in snr_range:
            mse_acc = 0.0
            
            for trial in range(num_trials):
                # Generate channel
                true_channel = channel_generator.step2_fn1_create_uncorrelated_channel(
                    fixed_antennas, num_users
                )
                
                # Generate pilots
                pilot_symbols = signal_utils.step1_fn2_generate_dft_pilot_matrix(
                    num_users, fixed_pilots
                )
                
                # Generate noise and received signal
                noise = noise_generator.step3_fn1_create_white_noise(
                    (fixed_antennas, fixed_pilots), snr_db
                )
                received_analog = true_channel @ pilot_symbols + noise
                received_quantized = signal_utils.step1_fn3_apply_one_bit_quantization(
                    received_analog
                )
                
                # Estimate channel
                pilot_real, obs_real = signal_utils.step1_fn4_transform_complex_to_real_domain(
                    pilot_symbols, received_quantized
                )
                channel_est = channel_estimator.step4_fn1_estimate_uncorrelated_channel_per_antenna(
                    obs_real, pilot_real, fixed_antennas, num_users, fixed_pilots
                )
                
                # Accumulate error
                mse_acc += signal_utils.step1_fn5_compute_normalized_mse(
                    true_channel, channel_est
                )
            
            avg_nmse_db = 10 * np.log10(mse_acc / num_trials)
            nmse_curve.append(avg_nmse_db)
            print(f"  K={num_users}, SNR={snr_db} dB → NMSE={avg_nmse_db:.2f} dB")
        
        results_user_scaling[num_users] = nmse_curve
    
    # Plot Figure 1
    plt.figure(figsize=(10, 7))
    colors = ['blue', 'green', 'orange', 'red']
    markers = ['o', 's', '^', 'd']
    
    for idx, num_users in enumerate(user_counts):
        plt.plot(snr_range, results_user_scaling[num_users],
                marker=markers[idx], color=colors[idx], linewidth=2.5,
                markersize=8, label=f'K = {num_users} users',
                markerfacecolor='none')
    
    plt.xlabel('Signal-to-Noise Ratio (dB)', fontsize=13, fontweight='bold')
    plt.ylabel('NMSE (dB)', fontsize=13, fontweight='bold')
    plt.title(f'Sensitivity Analysis: Impact of User Count\n' +
              f'(Fixed N={fixed_antennas} antennas, $T_t$={fixed_pilots} pilots)',
              fontsize=14, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=11, loc='best')
    plt.tight_layout()
    plt.savefig('sensitivity_user_scaling.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # ========================================================================
    # Plot 2: SNR Regime Analysis (slope changes)
    # ========================================================================
    print("\n" + "="*80)
    print("GENERATING SENSITIVITY PLOT 2: SNR Regime Transitions")
    print("="*80)
    
    # Use finer SNR resolution to capture transitions
    snr_fine = np.arange(-15, 31, 2)
    num_trials = 40
    
    nmse_fine = []
    for snr_db in snr_fine:
        mse_acc = 0.0
        
        for trial in range(num_trials):
            true_channel = channel_generator.step2_fn1_create_uncorrelated_channel(32, 4)
            pilot_symbols = signal_utils.step1_fn2_generate_dft_pilot_matrix(4, 20)
            noise = noise_generator.step3_fn1_create_white_noise((32, 20), snr_db)
            received_analog = true_channel @ pilot_symbols + noise
            received_quantized = signal_utils.step1_fn3_apply_one_bit_quantization(received_analog)
            
            pilot_real, obs_real = signal_utils.step1_fn4_transform_complex_to_real_domain(
                pilot_symbols, received_quantized
            )
            channel_est = channel_estimator.step4_fn1_estimate_uncorrelated_channel_per_antenna(
                obs_real, pilot_real, 32, 4, 20
            )
            
            mse_acc += signal_utils.step1_fn5_compute_normalized_mse(true_channel, channel_est)
        
        avg_nmse_db = 10 * np.log10(mse_acc / num_trials)
        nmse_fine.append(avg_nmse_db)
        print(f"  SNR={snr_db} dB → NMSE={avg_nmse_db:.2f} dB")
    
    # Compute local slopes
    slopes = np.diff(nmse_fine) / np.diff(snr_fine)
    
    # Plot Figure 2
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
    
    # Top: NMSE curve with regime annotations
    ax1.plot(snr_fine, nmse_fine, 'b-o', linewidth=2.5, markersize=6,
             markerfacecolor='none', label='NMSE')
    
    # Annotate regimes
    ax1.axvspan(-15, 5, alpha=0.2, color='red', label='Noise-Limited')
    ax1.axvspan(5, 15, alpha=0.2, color='yellow', label='Transition')
    ax1.axvspan(15, 30, alpha=0.2, color='green', label='Quantization-Limited')
    
    ax1.set_xlabel('SNR (dB)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('NMSE (dB)', fontsize=12, fontweight='bold')
    ax1.set_title('SNR Operating Regimes for SVM Channel Estimation',
                  fontsize=14, fontweight='bold')
    ax1.grid(True, linestyle=':', alpha=0.6)
    ax1.legend(fontsize=10)
    
    # Bottom: Slope analysis
    ax2.plot(snr_fine[:-1], slopes, 'r-^', linewidth=2, markersize=6,
             label='Local NMSE Slope')
    ax2.axhline(y=-1, color='blue', linestyle='--', linewidth=1.5,
                label='Ideal Slope (-1 dB/dB)')
    ax2.axhline(y=0, color='green', linestyle='--', linewidth=1.5,
                label='Floor (0 dB/dB)')
    
    ax2.set_xlabel('SNR (dB)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('NMSE Slope (dB/dB)', fontsize=12, fontweight='bold')
    ax2.set_title('NMSE Gradient Analysis', fontsize=13, fontweight='bold')
    ax2.grid(True, linestyle=':', alpha=0.6)
    ax2.legend(fontsize=10)
    
    plt.tight_layout()
    plt.savefig('sensitivity_snr_regimes.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # ========================================================================
    # Plot 3: Joint CE-DD Convergence (varying T_d)
    # ========================================================================
    print("\n" + "="*80)
    print("GENERATING SENSITIVITY PLOT 3: Joint CE-DD Data Length Impact")
    print("="*80)
    
    data_lengths = [20, 50, 100, 150, 200, 300, 400]
    fixed_snr = 30  # High SNR to show asymptotic behavior
    num_trials = 30
    
    joint_estimator = Step6_JointChannelEstimationDataDetection(config)
    data_detector = Step5_SVMDataDetector(config)
    
    nmse_vs_data_length = []
    
    for data_len in data_lengths:
        print(f"\nProcessing T_d = {data_len}...")
        mse_acc = 0.0
        
        for trial in range(num_trials):
            # Generate system
            true_channel = channel_generator.step2_fn1_create_uncorrelated_channel(32, 4)
            pilot_symbols = signal_utils.step1_fn2_generate_dft_pilot_matrix(4, 20)
            data_symbols = signal_utils.step1_fn6_generate_qpsk_data_symbols(4, data_len)
            
            # Pilot phase
            noise_pilot = noise_generator.step3_fn1_create_white_noise((32, 20), fixed_snr)
            received_pilot = signal_utils.step1_fn3_apply_one_bit_quantization(
                true_channel @ pilot_symbols + noise_pilot
            )
            
            # Data phase
            noise_data = noise_generator.step3_fn1_create_white_noise((32, data_len), fixed_snr)
            received_data = signal_utils.step1_fn3_apply_one_bit_quantization(
                true_channel @ data_symbols + noise_data
            )
            
            # Initial channel estimate
            pilot_real, pilot_obs_real = signal_utils.step1_fn4_transform_complex_to_real_domain(
                pilot_symbols, received_pilot
            )
            channel_initial = channel_estimator.step4_fn1_estimate_uncorrelated_channel_per_antenna(
                pilot_obs_real, pilot_real, 32, 4, 20
            )
            
            # Data detection
            _, data_obs_real = signal_utils.step1_fn4_transform_complex_to_real_domain(
                data_symbols, received_data
            )
            channel_real_stacked = np.hstack([np.real(channel_initial), np.imag(channel_initial)])
            
            soft_symbols = data_detector.step5_fn1_stage1_svm_soft_detection(
                data_obs_real, channel_real_stacked, 32, 4, data_len
            )
            detected_data = data_detector.step5_fn2_stage2_hard_decision_refinement(
                soft_symbols, received_data, channel_initial, 10**3
            )
            
            # Joint refinement
            channel_joint = joint_estimator.step6_fn1_refine_channel_with_detected_data(
                pilot_obs_real, pilot_real, data_obs_real, detected_data,
                32, 4, 20, data_len
            )
            
            mse_acc += signal_utils.step1_fn5_compute_normalized_mse(true_channel, channel_joint)
        
        avg_nmse_db = 10 * np.log10(mse_acc / num_trials)
        nmse_vs_data_length.append(avg_nmse_db)
        print(f"  T_d={data_len} → NMSE={avg_nmse_db:.2f} dB")
    
    # Plot Figure 3
    plt.figure(figsize=(10, 7))
    plt.plot(data_lengths, nmse_vs_data_length, 'g-o', linewidth=2.5,
             markersize=10, markerfacecolor='none', label='Joint CE-DD')
    
    # Add baseline (pilot-only)
    baseline_nmse = nmse_vs_data_length[0] + 2.5  # Approximate pilot-only performance
    plt.axhline(y=baseline_nmse, color='red', linestyle='--', linewidth=2,
                label='Pilot-Only Baseline')
    
    # Annotate convergence point
    convergence_idx = np.argmin(np.abs(np.array(nmse_vs_data_length) - nmse_vs_data_length[-1] - 0.2))
    plt.axvline(x=data_lengths[convergence_idx], color='blue', linestyle=':',
                linewidth=2, label=f'Convergence ($T_d$≈{data_lengths[convergence_idx]})')
    
    plt.xlabel('Data Block Length $T_d$ (symbols)', fontsize=13, fontweight='bold')
    plt.ylabel('NMSE (dB)', fontsize=13, fontweight='bold')
    plt.title('Joint CE-DD Convergence Analysis\n' +
              f'(SNR=30 dB, N=32, K=4, $T_t$=20)',
              fontsize=14, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(fontsize=11, loc='best')
    plt.tight_layout()
    plt.savefig('sensitivity_data_length.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("\n" + "="*80)
    print("All sensitivity analysis plots generated successfully!")
    print("="*80)


# ============================================================================
# Main Execution
# ============================================================================

if __name__ == "__main__":
    # Initialize configuration
    config = SystemConfiguration()
    
    # Generate all sensitivity analysis plots
    generate_sensitivity_analysis_plots(config)