## Dependencies

- Robust Control Toolbox and Symbolic Math Toolbox (tested on MATLAB R2024b)
- [mLF toolbox](https://github.com/cpoussot/mLF)
- [LFR toolbox v2.1](https://w3.onera.fr/smac/lfrt)

## Examples

- Example 1: Simplified mass-spring-damper (MSD) surrogate with mLF.
- Example 2: Synthetic function active subspace (AS) surrogate (adapted from [arXiv:1304.2070](https://arxiv.org/pdf/1304.2070)).
- Example 3: AS mLF surrogate for the simplified MSD.
- Example 4: Lightly damped MSD AS mLF surrogate + stability enforcement for the interpolant (see reference #3).
- ASM_compare: Simple MSD simulation: mLF vs ASM mLF   
- ASM_compare2: Lightly damped MSD simulation: mLF vs ASM mLF   

## Notes
- (Linear) MSD benchmark system is defined as in reference #1.
- The LFR toolbox calls `findsym()` (renamed to `symvar()` in newer versions of the Symbolic Math Toolbox) from inside `.p` files, so a substitute `findsym.m` is included in the repo.

## References
1. Olucha, E.J., Das, A. and Toth, R. (2026) "Interconnection of Mass-Spring-Damper systems: a scalable benchmark for surrogate modelling, analysis and control", Technical Report TUE CS. Available at: https://pure.tue.nl/ws/files/420844852/
2. A. C. Antoulas, I.-V. Gosea, and C. Poussot-Vassal, "On the Loewner framework, the Kolmogorov superposition theorem, and the curse of dimensionality," [arXiv:2405.00495](https://arxiv.org/abs/2405.00495).
3. I. V. Gosea, C. Poussot-Vassal, and A. C. Antoulas, "On enforcing stability for data-driven reduced-order models," *IEEE 29th Mediterranean Conference on Control and Automation (MED)*, Bari, Italy, June 2021, pp. 487–493. Available: [HAL](https://hal.science/hal-03300710/file/DTIS21084.pdf).
4. P. G. Constantine, *Active Subspaces*. Philadelphia, PA, USA: Society for Industrial and Applied Mathematics (SIAM), 2015.
5. J.-F. Magni, "Linear Fractional Representation toolbox for use with Matlab," Feb. 2006. Available with the SMAC Toolbox at [ONERA SMAC](https://w3.onera.fr/smac/lfrt).
