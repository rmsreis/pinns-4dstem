# Figure alt text

Short descriptions for the journal's alt-text fields. Update if a figure changes.

**Figure 1.** Schematic of the network: an (x, y) coordinate enters a stack of sine-activated layers of width 128 with a skip connection, and a linear output layer returns the strain components. Small image tiles above the layers show striped patterns that become more structured from the first layer to the last.

**Figure 2.** Four colour maps of the measured 180 by 400 pixel field: the strain components epsilon-xx, epsilon-yy and epsilon-xy, and the derived angle theta. Each shows diagonal bands that meet in chevron shapes, with fine speckle on top. Scale bars mark 1 micrometre.

**Figure 3.** Top: six copies of the epsilon-xx map overlaid with black dots marking retained probe positions, for 1, 5, 10, 25, 50 and 75 percent sampling. Bottom left: line plot of error relative to the data-only network against physics weight for each sampling level; curves dip below 1 at small weights and rise steeply at large weights for dense sampling. Bottom right: grid showing how often each physics weight was selected at each sampling level; the selected weight moves from 0.1 to 0.3 at sparse sampling down to zero at 75 percent.

**Figure 4.** Six reconstructed epsilon-xx maps for 1 to 75 percent sampling. At 1 percent only broad features and the strongest bands appear; from 10 percent the chevron bands are sharp, and finer detail appears as sampling increases.

**Figure 5.** Six maps of absolute error in epsilon-xx for 1 to 75 percent sampling. Error is bright along band edges at sparse sampling and fades to fine speckle at dense sampling.

**Figure 6.** Six line plots against sampling percentage for seven methods, with a shared legend below the panels. Top row: mean absolute error of the three strain components, falling with sampling; the anisotropic all-point Gaussian process is lowest at 1 and 5 percent and for epsilon-yy at most fractions, the selected-weight network is lowest for epsilon-xx and epsilon-xy from 25 percent, the 1,500-point Gaussian process is flat, and the fixed-weight network levels off above 10 percent. Bottom row: R-squared of epsilon-xx rising toward 0.95, and equilibrium and compatibility residuals, with a dotted line for the measured map.

**Figure 7.** Six panels for epsilon-xx at 10 percent sampling: the reference map, the Monte Carlo dropout mean and standard deviation, the retained probe positions, and the variational-inference mean and standard deviation. Both means show the chevron bands; the standard-deviation maps are brighter along the bands and their edges.

**Figures S1–S2.** As Figure 4, for epsilon-yy and epsilon-xy.

**Figures S3–S4.** As Figure 5, for epsilon-yy and epsilon-xy.

**Figures S5–S6.** As Figure 7, for epsilon-yy and epsilon-xy.

**Figure S7.** Top: three smooth colour maps of the synthetic strain components. Bottom: two line plots of mean absolute error against sampling percentage at 3 percent and 30 percent noise; the physics-informed networks and the Gaussian process lie well below the data-only network and compressed sensing.

**Figure S8.** Top: three colour maps of the synthetic strain components with domain walls, showing chevron bands that point to the right, as in Figure 2, of alternating strain on a smooth background. Bottom left: line plot of mean absolute error in epsilon-xx against sampling percentage for six methods; the Gaussian process on all points is lowest at every sampling level and the selected-weight network is next. Bottom centre: error relative to the data-only network against physics weight; curves dip below 1 at small weights and rise at large weights for dense sampling. Bottom right: grid showing how often each physics weight was selected; the selected weight moves from 0.1 to 0.3 at sparse sampling to 0 or 0.03 at 50 and 75 percent.
