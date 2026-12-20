Dear Editors,

Please consider our manuscript, “Physics-Informed Neural Networks for Sparse Strain-Field Reconstruction in 4D-STEM,” by Roberto dos Reis, Gabriel T. dos Santos, Yukun Liu, Xiaobing Hu, and Vinayak P. Dravid, for publication as a Regular Article in Microscopy and Microanalysis.

The manuscript asks when elastic priors improve the reconstruction of strain fields from sparsely sampled four-dimensional scanning transmission electron microscopy. It adds elastic-equilibrium and compatibility terms to a coordinate-based neural representation and chooses the weight of those terms for each reconstruction from held-out acquired points. On an experimental strain map, with five random masks per sampling fraction and scores at unacquired pixels, the selected weight improves the network at sparse sampling and falls to zero at dense sampling, where a fixed weight biases the result. The method is compared with compressed sensing, with a data-only network of the same capacity, and with Gaussian-process regression conditioned on all acquired points with isotropic and anisotropic kernels. The Gaussian process is as accurate as the network or more accurate at 10% sampling and below; the network is more accurate for two of the three strain components from 25% sampling. Two synthetic fields with known noise-free strain, reported in the Supplementary Material, show that the selection keeps a large weight where the elastic model holds and lowers it where the model fails at domain walls. The work is relevant to the journal's readership in quantitative microscopy and computational microanalysis.

A preprint is available at https://arxiv.org/abs/2608.01601v1. The submitted version differs from it: two implementation errors in the shear terms were corrected, the physics weight is now selected from the data, the evaluation uses repeated masks and unacquired pixels, and the Gaussian-process baseline is no longer limited to 1,500 points or to an isotropic kernel. The reported advantage over the Gaussian process is correspondingly smaller than in the preprint: it is limited to two of the three strain components of the experimental map at 25% sampling and above, and at sparser sampling the Gaussian process is as accurate or more accurate. The differences are listed in Supplementary Note 2.

[CONFIRM WITH ALL AUTHORS: approval of this submission, exclusive journal consideration, competing interests, and any related manuscripts.]

Sincerely,
Roberto dos Reis
Northwestern University
roberto.reis@northwestern.edu

[AI-use disclosure: complete and verify the draft in review-2026-11-02/AI-DISCLOSURE-DRAFT.md before submission if adopting substantive AI-assisted rewriting.]
