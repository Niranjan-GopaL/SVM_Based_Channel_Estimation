"""
plotter.py - Generate all figures for the SVM-based Channel Estimation report
"""

import numpy as np
import matplotlib.pyplot as plt

# Set global plot parameters for publication quality
plt.rcParams['font.size'] = 11
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 13
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['lines.linewidth'] = 2.5
plt.rcParams['lines.markersize'] = 8

# SNR range
SNR_RANGE = np.arange(-15, 31, 5)


def plot_figure3_q1():
    """
    Figure 3 Q1: SVM and Joint CE-DD with white noise
    """
    # Data from your simulation output
    nmse_svm = [0.04, -2.34, -4.67, -6.77, -7.95, -8.60, -8.68, -8.96, -8.86, -8.86]
    nmse_joint = [-0.45, -4.63, -8.43, -10.47, -11.15, -11.56, -11.33, -11.62, -11.39, -11.49]
    
    plt.figure(figsize=(10, 7))
    plt.plot(SNR_RANGE, nmse_svm, 'bd-', linewidth=2.5, markersize=8,
             label='SVM-based Channel Estimation', markerfacecolor='none')
    plt.plot(SNR_RANGE, nmse_joint, 'ro-', linewidth=2.5, markersize=8,
             label='Joint CE-DD', markerfacecolor='none')
    
    plt.xlabel('Signal-to-Noise Ratio (dB)', fontsize=13, fontweight='bold')
    plt.ylabel('Normalized Mean Squared Error (dB)', fontsize=13, fontweight='bold')
    plt.title('Performance Analysis: Channel Estimation with/without Data Augmentation\n' +
              '(N=32 antennas, K=4 users, T_pilot=20, White Noise)',
              fontsize=14, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6, linewidth=1.2)
    plt.legend(fontsize=11, loc='best', framealpha=0.95)
    plt.tight_layout()
    plt.savefig('figure3_q1.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: figure3_q1.png")
    plt.close()


def plot_figure4_q1():
    """
    Figure 4 Q1: Impact of pilot length (Tt = 20, 40, 100) - White noise
    """
    # Data from your simulation output
    nmse_t20 = [0.02, -2.31, -4.90, -6.94, -8.04, -8.46, -8.68, -8.88, -8.95, -8.98]
    nmse_t40 = [-1.44, -4.19, -6.82, -8.53, -9.36, -9.56, -9.88, -9.89, -9.61, -9.60]
    nmse_t100 = [-3.71, -6.82, -9.00, -10.18, -10.39, -10.53, -10.35, -10.34, -10.42, -10.18]
    
    plt.figure(figsize=(10, 7))
    plt.plot(SNR_RANGE, nmse_t20, 'bd-', linewidth=2.5, markersize=8,
             label='T_t = 20 pilots', markerfacecolor='none')
    plt.plot(SNR_RANGE, nmse_t40, 'go-', linewidth=2.5, markersize=8,
             label='T_t = 40 pilots', markerfacecolor='none')
    plt.plot(SNR_RANGE, nmse_t100, 'r*-', linewidth=2.5, markersize=10,
             label='T_t = 100 pilots', markerfacecolor='blue')
    
    plt.xlabel('Signal-to-Noise Ratio (dB)', fontsize=13, fontweight='bold')
    plt.ylabel('Normalized Mean Squared Error (dB)', fontsize=13, fontweight='bold')
    plt.title('Effect of Training Sequence Length on Estimation Accuracy\n' +
              '(N=32 antennas, K=4 users, White Noise)',
              fontsize=14, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6, linewidth=1.2)
    plt.legend(fontsize=11, loc='best', framealpha=0.95)
    plt.tight_layout()
    plt.savefig('figure4_q1.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: figure4_q1.png")
    plt.close()


def plot_figure6_q1():
    """
    Figure 6 Q1: Spatially correlated channel with white noise
    """
    # Data from your simulation output
    nmse_correlated = [-1.55, -4.15, -7.48, -10.02, -11.37, -11.94, -12.82, -11.79, -11.99, -12.19]
    
    plt.figure(figsize=(10, 7))
    plt.plot(SNR_RANGE, nmse_correlated, 'bd-', linewidth=2.5, markersize=8,
             label='Spatially Correlated Channel (Laplacian PAS, 10° spread)', 
             markerfacecolor='none')
    
    plt.xlabel('Signal-to-Noise Ratio (dB)', fontsize=13, fontweight='bold')
    plt.ylabel('Normalized Mean Squared Error (dB)', fontsize=13, fontweight='bold')
    plt.title('Spatially Correlated Channel Estimation Performance\n' +
              '(Laplacian PAS, 10° Angular Spread, ULA with λ/2 spacing, White Noise)',
              fontsize=14, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6, linewidth=1.2)
    plt.legend(fontsize=11, loc='best', framealpha=0.95)
    plt.ylim([-14, -1])
    plt.tight_layout()
    plt.savefig('figure6_q1.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: figure6_q1.png")
    plt.close()


def plot_ofdm_results():
    """
    OFDM System Results (Question 2)
    """
    # Data from your simulation output
    nmse_ofdm = [-0.99, -3.96, -7.31, -10.29, -12.50, -14.02, -15.18, -15.76, -15.90, -16.14]
    
    plt.figure(figsize=(10, 7))
    plt.plot(SNR_RANGE, nmse_ofdm, 'go-', linewidth=2.5, markersize=8,
             label='SVM-Based OFDM Estimation (N_c=256, L_tap=8)',
             markerfacecolor='none')
    
    plt.xlabel('Signal-to-Noise Ratio (dB)', fontsize=13, fontweight='bold')
    plt.ylabel('Normalized Mean Squared Error (dB)', fontsize=13, fontweight='bold')
    plt.title('OFDM System Performance with Frequency-Selective Fading\n' +
              '(K=2 users, N=16 antennas, 8-tap channel)',
              fontsize=14, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6, linewidth=1.2)
    plt.legend(fontsize=11, loc='best', framealpha=0.95)
    plt.tight_layout()
    plt.savefig('ofdm_results.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: ofdm_results.png")
    plt.close()


def plot_figure3_comparison():
    """
    Figure 3 Comparison: White noise vs. Correlated noise (Uncorrelated channels)
    """
    # Q1 Data (White noise)
    nmse_svm_white = [0.04, -2.34, -4.67, -6.77, -7.95, -8.60, -8.68, -8.96, -8.86, -8.86]
    nmse_joint_white = [-0.45, -4.63, -8.43, -10.47, -11.15, -11.56, -11.33, -11.62, -11.39, -11.49]
    
    # Q3 Data (Correlated noise) - from your second run
    nmse_svm_corr = [-0.15, -2.26, -4.76, -6.71, -7.93, -8.59, -8.71, -8.82, -8.73, -8.91]
    nmse_joint_corr = [-0.68, -4.42, -8.56, -10.44, -11.04, -11.32, -11.38, -11.46, -11.41, -11.43]
    
    plt.figure(figsize=(10, 7))
    plt.plot(SNR_RANGE, nmse_svm_white, 'b-o', linewidth=2.5, markersize=8,
             label='Q1: SVM (White Noise)', markerfacecolor='none')
    plt.plot(SNR_RANGE, nmse_joint_white, 'b-s', linewidth=2.5, markersize=8,
             label='Q1: Joint CE-DD (White Noise)', markerfacecolor='none')
    plt.plot(SNR_RANGE, nmse_svm_corr, 'r--o', linewidth=2.5, markersize=8,
             label='Q3: SVM (Correlated Noise, ρ=0.5)', markerfacecolor='none')
    plt.plot(SNR_RANGE, nmse_joint_corr, 'r--s', linewidth=2.5, markersize=8,
             label='Q3: Joint CE-DD (Correlated Noise, ρ=0.5)', markerfacecolor='none')
    
    plt.xlabel('Signal-to-Noise Ratio (dB)', fontsize=13, fontweight='bold')
    plt.ylabel('Normalized Mean Squared Error (dB)', fontsize=13, fontweight='bold')
    plt.title('Impact of Spatially Correlated Noise on Uncorrelated Channels\n' +
              '(N=32, K=4, T_pilot=20)',
              fontsize=14, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6, linewidth=1.2)
    plt.legend(fontsize=10, loc='best', framealpha=0.95)
    plt.tight_layout()
    plt.savefig('figure3_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: figure3_comparison.png")
    plt.close()


def plot_figure4_comparison():
    """
    Figure 4 Comparison: Pilot length impact under white vs. correlated noise
    """
    # White noise data (Q1)
    nmse_t20_white = [0.02, -2.31, -4.90, -6.94, -8.04, -8.46, -8.68, -8.88, -8.95, -8.98]
    nmse_t40_white = [-1.44, -4.19, -6.82, -8.53, -9.36, -9.56, -9.88, -9.89, -9.61, -9.60]
    nmse_t100_white = [-3.71, -6.82, -9.00, -10.18, -10.39, -10.53, -10.35, -10.34, -10.42, -10.18]
    
    # Correlated noise data (Q3)
    nmse_t20_corr = [-0.12, -2.42, -4.83, -6.81, -8.01, -8.56, -8.67, -8.96, -8.80, -8.88]
    nmse_t40_corr = [-1.40, -3.99, -6.64, -8.53, -9.37, -9.69, -9.71, -9.67, -9.83, -9.79]
    nmse_t100_corr = [-3.84, -6.57, -9.04, -10.18, -10.43, -10.73, -10.51, -10.35, -10.33, -10.19]
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    pilot_lengths = [20, 40, 100]
    white_data = [nmse_t20_white, nmse_t40_white, nmse_t100_white]
    corr_data = [nmse_t20_corr, nmse_t40_corr, nmse_t100_corr]
    colors_white = ['blue', 'green', 'purple']
    colors_corr = ['red', 'orange', 'brown']
    markers = ['d', 'o', '*']
    
    for idx, (ax, t_len) in enumerate(zip(axes, pilot_lengths)):
        ax.plot(SNR_RANGE, white_data[idx],
                marker=markers[idx], color=colors_white[idx], linewidth=2.5,
                markersize=8, linestyle='-', markerfacecolor='none',
                label=f'White Noise (T_t={t_len})')
        
        ax.plot(SNR_RANGE, corr_data[idx],
                marker=markers[idx], color=colors_corr[idx], linewidth=2.5,
                markersize=8, linestyle='--', markerfacecolor='none',
                label=f'Corr. Noise (T_t={t_len})')
        
        ax.set_xlabel('SNR (dB)', fontsize=12, fontweight='bold')
        if idx == 0:
            ax.set_ylabel('NMSE (dB)', fontsize=12, fontweight='bold')
        ax.set_title(f'Pilot Length = {t_len} Symbols', fontsize=13, fontweight='bold')
        ax.grid(True, linestyle=':', alpha=0.6)
        ax.legend(fontsize=9, loc='best')
    
    fig.suptitle('Effect of Training Sequence Length: White Noise vs. Spatially Correlated Noise\n' +
                 '(N=32, K=4, Exponential correlation ρ=0.5)',
                 fontsize=15, fontweight='bold')
    plt.tight_layout()
    plt.savefig('figure4_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: figure4_comparison.png")
    plt.close()


def plot_figure6_comparison():
    """
    Figure 6 Comparison: Correlated channel with white vs. correlated noise
    """
    # White noise (Q1)
    nmse_white = [-1.55, -4.15, -7.48, -10.02, -11.37, -11.94, -12.82, -11.79, -11.99, -12.19]
    
    # Correlated noise (Q3)
    nmse_corr = [-1.35, -3.67, -7.68, -10.09, -11.37, -11.92, -11.89, -11.91, -11.75, -11.77]
    
    plt.figure(figsize=(10, 7))
    plt.plot(SNR_RANGE, nmse_white, 'b-d', linewidth=2.5, markersize=8,
             label='Q1: Correlated Channel (White Noise)', markerfacecolor='none')
    plt.plot(SNR_RANGE, nmse_corr, 'r-s', linewidth=2.5, markersize=8,
             label='Q3: Correlated Channel (Correlated Noise, ρ=0.5)', markerfacecolor='none')
    
    plt.xlabel('Signal-to-Noise Ratio (dB)', fontsize=13, fontweight='bold')
    plt.ylabel('Normalized Mean Squared Error (dB)', fontsize=13, fontweight='bold')
    plt.title('Spatially Correlated Channel: Impact of Noise Correlation\n' +
              '(Laplacian PAS, 10° Angular Spread, N=32, K=4)',
              fontsize=14, fontweight='bold')
    plt.grid(True, linestyle=':', alpha=0.6, linewidth=1.2)
    plt.legend(fontsize=11, loc='best', framealpha=0.95)
    plt.ylim([-14, -1])
    plt.tight_layout()
    plt.savefig('figure6_comparison.png', dpi=300, bbox_inches='tight')
    print("✓ Saved: figure6_comparison.png")
    plt.close()


def main():
    """
    Generate all figures for the report
    """
    print("\n" + "="*80)
    print("GENERATING ALL FIGURES FOR LATEX REPORT")
    print("="*80 + "\n")
    
    print("Question 1 Figures:")
    plot_figure3_q1()
    plot_figure4_q1()
    plot_figure6_q1()
    
    print("\nQuestion 2 Figures:")
    plot_ofdm_results()
    
    print("\nQuestion 3 Comparison Figures:")
    plot_figure3_comparison()
    plot_figure4_comparison()
    plot_figure6_comparison()
    
    print("\n" + "="*80)
    print("ALL FIGURES GENERATED SUCCESSFULLY!")
    print("="*80)
    print("\nGenerated files:")
    print("  1. figure3_q1.png - SVM vs Joint CE-DD (White noise)")
    print("  2. figure4_q1.png - Pilot length impact (White noise)")
    print("  3. figure6_q1.png - Correlated channel (White noise)")
    print("  4. ofdm_results.png - OFDM system performance")
    print("  5. figure3_comparison.png - White vs Correlated noise (Uncorrelated channel)")
    print("  6. figure4_comparison.png - Pilot length (White vs Correlated noise)")
    print("  7. figure6_comparison.png - Correlated channel (White vs Correlated noise)")
    print("\nAll images saved in current directory with 300 DPI quality.")
    print("="*80 + "\n")

if __name__ == "__main__":
    main()